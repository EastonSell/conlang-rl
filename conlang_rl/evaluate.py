"""Score a model, or the checkpoints of an RL run, on the Kaggle benchmark's 240 puzzles, graded as the Kaggle
notebooks graded them (same prompt, sampling and checker; one sample per puzzle by default).

    python -m conlang_rl.evaluate --out runs/eval_start            # the starting model
    python -m conlang_rl.evaluate --watch runs/grpo                # each checkpoint as it appears, on the smaller GPU
    python -m conlang_rl.evaluate --watch runs/grpo --once         # score all unscored checkpoints sequentially and exit
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .models import DEFAULT_MODEL, run_model, split_model


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", default=None, help=f"base model, as repo, repo@version or folder (default: the run's model with --watch, else {DEFAULT_MODEL})")
    ap.add_argument("--adapter", default=None, help="a LoRA adapter folder to score on top of --model")
    ap.add_argument("--watch", default=None, help="an RL run folder: score the starting model, then every checkpoint as it appears")
    ap.add_argument("--once", action="store_true", help="with --watch: score step_0 and all unscored checkpoints sequentially, then exit")
    ap.add_argument("--out", default=None, help="where to write results (default: <run>/eval with --watch)")
    ap.add_argument("--gpu", default="smallest", help="largest, smallest, or an nvidia-smi index")
    ap.add_argument("--n", type=int, default=1, help="samples per puzzle")
    ap.add_argument("--max-tokens", type=int, default=7168)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--memory", type=float, default=0.88, help="share of GPU memory for vLLM")
    ap.add_argument("--kv-cache-dtype", default=None, help="vLLM KV-cache dtype (e.g. fp8 or auto)")
    ap.add_argument("--enforce-eager", action="store_true", help="disable CUDA graphs in vLLM (less VRAM, slower)")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N puzzles (0: all 240)")
    ap.add_argument("--fresh", type=int, default=0, metavar="N", help="score N new puzzles of the benchmark's kind instead of the benchmark (a multiple of 16)")
    ap.add_argument("--stratified", action="store_true", help="when --limit > 0, draw a stratified sample across all cells")
    ap.add_argument("--no-thinking", action="store_true", help="disable thinking mode in chat template")
    ap.add_argument("--poll", type=int, default=120, help="seconds between looks for new checkpoints")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def summarize(graded: list[dict]) -> dict:
    """Accuracy over all samples; the 95% CI treats puzzles as the unit (samples of one puzzle are correlated)."""
    per = defaultdict(list)
    meta = {}
    for g in graded:
        per[g["puzzle_id"]].append(float(g["correct"]))
        meta[g["puzzle_id"]] = g
    accs = {pid: statistics.fmean(v) for pid, v in per.items()}
    vals = list(accs.values())
    ci = 1.96 * statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
    out = {
        "accuracy": round(statistics.fmean(vals), 4),
        "ci95": round(ci, 4),
        "puzzles": len(vals),
        "samples_per_puzzle": max(len(v) for v in per.values()),
        "answered": round(statistics.fmean(float(g["answered"]) for g in graded), 4),
        "closed_reasoning": round(statistics.fmean(float(g["closed"]) for g in graded), 4),
        "cut_off": round(statistics.fmean(float(g["finish_reason"] == "length") for g in graded), 4),
        "median_output_tokens": int(statistics.median(g["output_tokens"] for g in graded)),
    }
    for col in ("mode", "script", "direction"):
        groups = defaultdict(list)
        for pid, a in accs.items():
            groups[meta[pid][col]].append(a)
        out[f"by_{col}"] = {k: round(statistics.fmean(v), 4) for k, v in sorted(groups.items())}
    return out


class Scorer:
    def __init__(self, args, model: str, lora: bool, *, lora_rank: int | None = None, enable_thinking: bool = True):
        import os

        from transformers import AutoTokenizer

        from .puzzles import benchmark_puzzles, fresh_puzzles, stratified_benchmark_sample
        from .rollout import cuda_tools_for_jit, vllm_dtype

        dtype = vllm_dtype()
        if dtype == "half":
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        if args.kv_cache_dtype and args.kv_cache_dtype.startswith("fp8"):
            os.environ.update(cuda_tools_for_jit())
        from vllm import LLM, SamplingParams

        self.args = args
        all_puzzles = fresh_puzzles(args.fresh) if args.fresh else benchmark_puzzles()
        if args.limit and args.stratified:
            self.puzzles = stratified_benchmark_sample(all_puzzles, args.limit)
        elif args.limit:
            self.puzzles = all_puzzles[: args.limit]
        else:
            self.puzzles = all_puzzles
        repo, revision = split_model(model)
        tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.prompts = []
        for p in self.puzzles:
            msgs = [{"role": "user", "content": p["prompt"]}]
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
            except TypeError:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            self.prompts.append({"prompt_token_ids": tok(text, add_special_tokens=False)["input_ids"]})
        rank = lora_rank if lora_rank is not None else args.lora_rank
        kw: dict = dict(enable_lora=True, max_lora_rank=rank, max_loras=1) if lora else {}
        if args.kv_cache_dtype:
            kw["kv_cache_dtype"] = args.kv_cache_dtype
        if args.enforce_eager:
            kw["enforce_eager"] = True
        self.llm = LLM(model=repo, revision=revision, tokenizer_revision=revision, dtype=dtype, max_model_len=args.max_model_len, gpu_memory_utilization=args.memory,
                       seed=args.seed, enable_prefix_caching=True, **kw)
        self.params = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, max_tokens=args.max_tokens)
        self.lora_id = 0

    def score(self, adapter: str | None, tag: str, out_dir: Path) -> dict:
        from .grading import grade

        lora = None
        if adapter:
            from vllm.lora.request import LoRARequest

            self.lora_id += 1
            lora = LoRARequest(f"eval-{self.lora_id}", self.lora_id, str(adapter))
        t = time.time()
        outs = self.llm.generate(self.prompts, self.params, lora_request=lora, use_tqdm=True)
        graded = []
        for p, o in zip(self.puzzles, outs):
            for k, c in enumerate(o.outputs):
                g = grade(c.text, p["answers"])
                graded.append({"puzzle_id": p["puzzle_id"], "sample": k, "mode": p["mode"], "script": p["script"], "direction": p["direction"],
                               "correct": g.correct, "answered": g.answered, "closed": g.closed, "predicted": g.predicted,
                               "reference": p["answers"][0], "output_tokens": len(c.token_ids), "finish_reason": c.finish_reason, "text": c.text})
        summary = summarize(graded) | {"adapter": adapter, "minutes": round((time.time() - t) / 60, 1)}
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"{tag}_generations.jsonl", "w", encoding="utf-8") as f:
            for g in graded:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        (out_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2))
        print(f"{tag}: accuracy {summary['accuracy']:.3f} ± {summary['ci95']:.3f} | answered {summary['answered']:.2f} | "
              f"cut off {summary['cut_off']:.2f} | {summary['minutes']:.0f} min", flush=True)
        return summary


def _adapter_lora_rank(adapter: str | None, fallback: int) -> int:
    if adapter:
        cfg_path = Path(adapter) / "adapter_config.json"
        if cfg_path.exists():
            try:
                r = json.loads(cfg_path.read_text(encoding="utf-8")).get("r")
                if isinstance(r, int) and not isinstance(r, bool) and r > 0:
                    return max(fallback, r)
            except (OSError, ValueError):
                pass
    return fallback


def main(argv=None) -> None:
    args = parse_args(argv)
    from . import gpus

    gpus.select(args.gpu)
    if args.watch:
        run = Path(args.watch)
        config = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
        model = args.model or run_model(config)
        lora_rank = config.get("lora_r", args.lora_rank)
        enable_thinking = (not args.no_thinking) and (not config.get("no_thinking", False))
        out = Path(args.out) if args.out else run / "eval"
        scorer = Scorer(args, model, lora=True, lora_rank=lora_rank, enable_thinking=enable_thinking)
        if not (out / "step_0.json").exists():
            scorer.score(None, "step_0", out)
        while True:
            ckpts = sorted((run / "checkpoints").glob("step_*"), key=lambda p: int(p.name.split("_")[1]))
            todo = [c for c in ckpts if (c / "state.json").exists() and not (out / f"{c.name}.json").exists()]
            if not todo:
                if args.once:
                    break
                time.sleep(args.poll)
                continue
            if args.once:
                for c in todo:
                    scorer.score(str(c / "adapter"), c.name, out)
                break
            c = todo[-1]  # the newest; older unscored ones are skipped when training outpaces scoring
            scorer.score(str(c / "adapter"), c.name, out)
    else:
        model = args.model or DEFAULT_MODEL
        out = Path(args.out or "runs/eval")
        tag = Path(args.adapter).parent.name if args.adapter else "start"
        lora_rank = _adapter_lora_rank(args.adapter, args.lora_rank)
        Scorer(args, model, lora=bool(args.adapter), lora_rank=lora_rank, enable_thinking=not args.no_thinking).score(args.adapter, tag, out)


if __name__ == "__main__":
    main()
