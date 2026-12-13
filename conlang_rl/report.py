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
        metrics = [json.loads(l) for l in open(run / "metrics.jsonl", encoding="utf-8")] if (run / "metrics.jsonl").exists() else []
        if metrics:
            last = metrics[-10:]
            print(f"training: {metrics[-1]['step']} steps; last {len(last)} steps: pass rate {statistics.fmean(m['pass_rate'] for m in last):.3f}, "
                  f"cut off {statistics.fmean(m['cut_off'] for m in last):.3f}, {statistics.fmean(m['mean_tokens'] for m in last):,.0f} tokens per answer")
        evals = sorted((run / "eval").glob("step_*.json"), key=lambda p: int(p.stem.split("_")[1]))
        if not evals:
            print("no benchmark scores yet (run conlang_rl.evaluate --watch on this run)")
            continue
        print("| step | accuracy | grammar | olympiad | latin | hebrew | arabic | answered | cut off |")
        print("|---|---|---|---|---|---|---|---|---|")
        for e in evals:
            s = json.loads(e.read_text())
            bm, bs = s["by_mode"], s["by_script"]
            print(f"| {e.stem.split('_')[1]} | {s['accuracy']:.3f} ± {s['ci95']:.3f} | {bm.get('grammar', 0):.3f} | {bm.get('olympiad', 0):.3f} | "
                  f"{bs.get('latin', 0):.3f} | {bs.get('hebrew', 0):.3f} | {bs.get('arabic', 0):.3f} | {s['answered']:.2f} | {s['cut_off']:.2f} |")


if __name__ == "__main__":
    main()
