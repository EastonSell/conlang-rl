"""Compare RL runs: benchmark scores of each scored checkpoint, and the training pass rate.

    python -m conlang_rl.report runs/grpo runs/gradot
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def main(argv=None) -> None:
    runs = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    if not runs:
        raise SystemExit("usage: python -m conlang_rl.report RUN [RUN ...]")
    for run in runs:
        print(f"\n## {run}")
        if (run / "metrics.jsonl").exists():
            with open(run / "metrics.jsonl", encoding="utf-8") as f:
                metrics = [json.loads(l) for l in f if l.strip()]
        else:
            metrics = []
        if metrics:
            total_hrs = sum(m.get("seconds", {}).get("total", 0) for m in metrics) / 3600
            first = metrics[: min(10, len(metrics))]
            last = metrics[-min(10, len(metrics)):]
            tok_s_vals = [
                m["tokens_per_second"] if "tokens_per_second" in m else m.get("gen_tok_s")
                for m in metrics
                if (m.get("tokens_per_second") is not None or m.get("gen_tok_s") is not None)
            ]
            nll_vals = [
                m["mean_nll"] if "mean_nll" in m else m.get("entropy_est")
                for m in last
                if (m.get("mean_nll") is not None or m.get("entropy_est") is not None)
            ]
            speed_str = f", avg {statistics.fmean(tok_s_vals):,.0f} tok/s" if tok_s_vals else ""
            nll_str = f", nll {statistics.fmean(nll_vals):.2f}" if nll_vals else ""
            print(
                f"training: {metrics[-1]['step']} steps ({total_hrs:.2f}h{speed_str}); "
                f"first {len(first)} -> last {len(last)} steps: "
                f"pass {statistics.fmean(m['pass_rate'] for m in first):.3f} -> {statistics.fmean(m['pass_rate'] for m in last):.3f}, "
                f"cut off {statistics.fmean(m['cut_off'] for m in first):.3f} -> {statistics.fmean(m['cut_off'] for m in last):.3f}, "
                f"{statistics.fmean(m['mean_tokens'] for m in last):,.0f} tok/ans{nll_str}"
            )
        evals = sorted((run / "eval").glob("step_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        inline_evals = sorted((run / "eval_inline").glob("step_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        if not evals and not inline_evals:
            print("no benchmark scores yet (run conlang_rl.evaluate --watch on this run, or pass --eval-every)")
            continue
        if evals:
            parsed = [(int(e.stem.split("_")[1]), json.loads(e.read_text())) for e in evals]
            best_step = max(parsed, key=lambda x: x[1]["accuracy"])[0]
            print("| step | accuracy | grammar | olympiad | latin | hebrew | arabic | answered | cut off | n |")
            print("|---|---|---|---|---|---|---|---|---|---|")
            for step_n, s in parsed:
                bm, bs = s["by_mode"], s["by_script"]
                mark = " *" if step_n == best_step and len(parsed) > 1 else ""
                print(
                    f"| {step_n}{mark} | {s['accuracy']:.3f} ± {s['ci95']:.3f} | {bm.get('grammar', 0):.3f} | {bm.get('olympiad', 0):.3f} | "
                    f"{bs.get('latin', 0):.3f} | {bs.get('hebrew', 0):.3f} | {bs.get('arabic', 0):.3f} | "
                    f"{s['answered']:.2f} | {s['cut_off']:.2f} | {s.get('puzzles', 240)} |"
                )
        if inline_evals:
            print("\ninline eval (separate protocol from benchmark eval):")
            print("| step | accuracy | n | max_tokens | kv | answered | cut off |")
            print("|---|---|---|---|---|---|---|")
            for e in inline_evals:
                s = json.loads(e.read_text())
                step_n = int(e.stem.split("_")[1])
                print(
                    f"| {step_n} | {s['accuracy']:.3f} ± {s['ci95']:.3f} | {s.get('puzzles', '?')} | "
                    f"{s.get('max_tokens', '?')} | {s.get('kv_cache_dtype', '?')} | {s['answered']:.2f} | {s['cut_off']:.2f} |"
                )


if __name__ == "__main__":
    main()
