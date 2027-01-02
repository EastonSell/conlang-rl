"""RL on endless generated conlang puzzles: sample a group of answers per puzzle, reward exact correctness,
and update a LoRA adapter with group-relative advantages. --method grad-ot adds the Grad-OT bonus.

    python -m conlang_rl.train --method grpo --out runs/grpo
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import os
import shutil
import signal
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .models import DEFAULT_MODEL

# DEFAULT_MODEL's accuracy on the benchmark's 240 puzzles per bucket (complete rescoring on the 5070 Ti: 2 samples each,
# 0.6 / 0.95 / 20, 7,168 tokens; eval/complete/results.json in the model repo): the stream's starting pass rates, so the
# first steps already lean toward puzzles it can sometimes solve.
DEFAULT_MODEL_PASS_RATE = {
    ("grammar", "latin", "to_english"): 0.483, ("grammar", "latin", "to_language"): 0.333,
    ("grammar", "hebrew", "to_english"): 0.033, ("grammar", "hebrew", "to_language"): 0.0,
    ("grammar", "arabic", "to_english"): 0.033, ("grammar", "arabic", "to_language"): 0.067,
    ("olympiad", "latin", "to_english"): 0.0, ("olympiad", "latin", "to_language"): 0.0,
    ("olympiad", "hebrew", "to_english"): 0.0, ("olympiad", "hebrew", "to_language"): 0.0,
    ("olympiad", "arabic", "to_english"): 0.0, ("olympiad", "arabic", "to_language"): 0.0,
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="starting model (Hugging Face repo, repo@version, or folder); RL trains a new LoRA on top")
    ap.add_argument("--out", required=True, help="run folder: metrics, samples, adapters, checkpoints")
    ap.add_argument("--method", choices=("grpo", "grad-ot"), default="grpo", help="grad-ot adds the Grad-OT reward bonus; everything else is identical")
    ap.add_argument("--steps", type=int, default=0, help="stop after this many steps (0: run until stopped)")
    ap.add_argument("--puzzles-per-step", type=int, default=16)
    ap.add_argument("--group-size", type=int, default=8, help="answers sampled per puzzle")
    ap.add_argument("--max-new-tokens", type=int, default=3072, help="reasoning budget: an answer still reasoning here is told to answer now (see --answer-tokens)")
    ap.add_argument("--no-stop-loops", action="store_true", help="let answers that repeat themselves run to the budget instead of stopping them and forcing an answer")
    ap.add_argument("--answer-tokens", type=int, default=384, help="tokens for the forced reply after the budget runs out (0: no forcing; cut-off answers count as no answer)")
    ap.add_argument("--forced-penalty", type=float, default=0.0, help="subtracted from the reward of a forced answer. 0 by default: at 0.3 (with --no-answer-reward -0.5) run 1 learned to answer fast instead of right and lost 3.1 points on the benchmark")
    ap.add_argument("--max-model-len", type=int, default=None, help="default: --max-prompt-tokens, --max-new-tokens and --answer-tokens together")
    ap.add_argument("--temperature", type=float, default=0.6, help="sampling temperature; the trainer's log-probabilities use the same one")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20, help="0: no top-k cut. 0.6 / 0.95 / 20 are the benchmark's (and Qwen3's thinking-mode) settings")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=3)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--kl-coef", type=float, default=0.0, help="k3 KL penalty to the starting model (the writeup used 0.015; costs one more forward pass per answer)")
    ap.add_argument("--advantage", choices=("rank", "grpo"), default="rank", help="rank: the writeup's quantile ranks, best doubled; grpo: (r - mean) / std")
    ap.add_argument("--no-answer-reward", type=float, default=0.0, help="reward for an answer with no <answer> after its reasoning; wrong answers get 0, right ones 1. 0 by default, so only right against wrong orders a group (see --forced-penalty)")
    ap.add_argument("--partial-credit", type=float, default=0.0, help="opt-in scale C in [0, 1) for wrong-answer similarity credit added to r_shape (0: off)")
    ap.add_argument("--shaping-weight", type=float, default=None, help="opt-in weight w for split advantages A = A_correct + w * A_shape within equal-correctness answers (unset: single ranking on total reward)")
    ap.add_argument("--shaping-advantage", choices=("rank", "grpo", "centered"), default=None, help="advantage transform for the shaping term when --shaping-weight is set (unset: same as --advantage; centered: raw r_shape - stratum mean)")
    ap.add_argument("--ppo-epochs", type=int, default=1, help="gradient epochs per rollout batch (>1 enables DAPO/GRPO clipped surrogate)")
    ap.add_argument("--mini-batches", type=int, default=1, help="optimizer mini-batches per epoch (>1 enables clipped surrogate)")
    ap.add_argument("--clip-eps-low", type=float, default=0.2, help="lower PPO/DAPO clipping epsilon")
    ap.add_argument("--clip-eps-high", type=float, default=0.28, help="upper PPO/DAPO clipping epsilon (DAPO clip-higher)")
    ap.add_argument("--ot-lambda", type=float, default=0.25)
    ap.add_argument("--ot-dim", type=int, default=512)
    ap.add_argument("--ot-layers", type=int, default=4, help="top decoder layers whose projection gradients are sketched")
    ap.add_argument("--ot-modules", choices=("attn", "all"), default="attn", help="attn: q/k/v/o projections, as in the writeup; all: also the MLP")
    ap.add_argument("--no-adaptive", action="store_true", help="draw buckets by fixed shares instead of leaning toward half-solved ones")
    ap.add_argument("--bucket-floor", type=float, default=0.05, help="minimum adaptive sampling floor per bucket")
    ap.add_argument("--no-bucket-prior", action="store_true", help="start every bucket's pass rate as unknown instead of the default model's benchmark accuracy")
    ap.add_argument("--generator", choices=("v1", "v2"), default="v1", help="v2: puzzles from conlang_gen2, with about 1,000 English words and 90 scripts (see V2.md)")
    ap.add_argument("--max-prompt-tokens", type=int, default=None, help="room for the prompt; longer v2 puzzles are skipped (default: 1,280, which fits every v1 prompt, or 2,048 for v2)")
    ap.add_argument("--first-seed", type=int, default=10**9, help="generator seed of the first puzzle")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", choices=("vllm", "hf"), default="vllm")
    ap.add_argument("--hf-batch-size", type=int, default=8, help="batch size for --engine hf generation")
    ap.add_argument("--gpu", default="largest", help="largest, smallest, or an nvidia-smi index")
    ap.add_argument("--vllm-memory", type=float, default=None, help="share of GPU memory for vLLM (default: all that is free less 1.5 GB with sleep mode, 0.40 without)")
    ap.add_argument("--kv-cache-dtype", default=None, help="vLLM's KV cache type: fp8 (default on RTX 40 series and newer: about 1.9x the tokens/s) or auto (the model's own type; the default on older GPUs)")
    ap.add_argument("--vllm-quantization", default=None, help="(experimental) vLLM quantization (e.g. fp8 or bitsandbytes for larger models)")
    ap.add_argument("--no-vllm-sleep", action="store_true", help="keep vLLM's memory while training (needs a lower --vllm-memory)")
    ap.add_argument("--no-grad-checkpointing", action="store_true", help="(experimental) disable activation checkpointing for faster training when VRAM allows; refused if estimated activations exceed free VRAM")
    ap.add_argument("--no-thinking", action="store_true", help="disable thinking mode in chat template")
    ap.add_argument("--load-in-4bit", action="store_true", help="(experimental) load base model in 4-bit NF4 QLoRA (needs bitsandbytes and matching --vllm-quantization)")
    ap.add_argument("--enforce-eager", action="store_true", help="no CUDA graphs in vLLM: less memory, slower")
    ap.add_argument("--logit-chunk", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--keep-checkpoints", type=int, default=0, help="keep only the newest N checkpoints (0: keep all)")
    ap.add_argument("--eval-every", type=int, default=0, help="run inline benchmark evaluation every N steps reusing the rollout engine (0: off)")
    ap.add_argument("--eval-limit", type=int, default=64, help="stratified benchmark puzzles for inline --eval-every (multiples of 16 keep exact 2:1:1 script balance; 0: all 240)")
    ap.add_argument("--eval-max-tokens", type=int, default=4096, help="max tokens for inline evaluation")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-resume", action="store_true", help="start over even if the run folder has checkpoints")
    ap.add_argument("--no-sampler-guard", action="store_true", help="disable automatic detection/stop (and vLLM restart) when the sampler outputs degenerate batches")
    return ap.parse_args(argv)


def grade_sample(text: str, answers: list[str], **compare):
    from .grading import grade

    return grade(text, answers, **compare)


def how_to_compare(puzzle: dict) -> dict:
    """Version two's puzzles are compared without dropping accents and vowel signs, as version one's are."""
    if "spaces" not in puzzle:
        return {}
    from .conlang_gen2 import normalize

    return {"same": functools.partial(normalize, spaces=puzzle["spaces"])}


def reward_of(g, no_answer_reward: float, forced: bool = False, forced_penalty: float = 0.0,
              partial_credit: float = 0.0, sim: float = 0.0) -> float:
    """1 right, 0 wrong (or partial_credit * sim), no_answer_reward with no answer; a forced answer loses forced_penalty."""
    if not g.answered:
        return no_answer_reward
    base = 1.0 if g.correct else partial_credit * sim
    return base - (forced_penalty if forced else 0.0)


def reward_parts(g, no_answer_reward: float, forced: bool = False, forced_penalty: float = 0.0,
                 partial_credit: float = 0.0, sim: float = 0.0) -> tuple[float, float]:
    """Split reward into (correctness, shaping) so shaping can be weighted separately via --shaping-weight."""
    if not g.answered:
        return 0.0, no_answer_reward
    if g.correct:
        return 1.0, (-forced_penalty if forced else 0.0)
    return 0.0, partial_credit * sim - (forced_penalty if forced else 0.0)


def is_degenerate_step(pass_rate: float, answered: float, looped: float) -> bool:
    """Whether a sampled batch indicates a corrupted/stalled sampler (0 solved with extreme looping or dropped answers)."""
    return pass_rate == 0.0 and (looped >= 0.5 or answered <= 0.25)


def _check_uncheckpointed_vram(config, max_model_len: int, dtype, free_bytes: int, reserve_gib: float = 1.5) -> None:
    from .policy import estimate_uncheckpointed_activation_gib

    need_gib = estimate_uncheckpointed_activation_gib(config, max_model_len, dtype)
    avail_gib = max(0.0, free_bytes / 2**30 - reserve_gib)
    if need_gib > avail_gib:
        raise SystemExit(
            f"--no-grad-checkpointing needs an estimated {need_gib:.1f} GiB for activations at "
            f"--max-model-len {max_model_len}, but only {avail_gib:.1f} GiB is available after loading the model "
            f"({free_bytes / 2**30:.1f} GiB free, {reserve_gib:.1f} GiB headroom). "
            "Lower --max-new-tokens/--max-model-len or drop --no-grad-checkpointing."
        )


def vllm_memory_share(reserve_gib: float = 1.5) -> float:
    """All the GPU memory that is free now (the display and other programs keep theirs), less what the trainer keeps
    on the GPU while vLLM samples: its CUDA context, the adapter and the optimizer state."""
    import torch

    free, total = torch.cuda.mem_get_info()
    return round(max(0.3, min(0.92, (free - reserve_gib * 2**30) / total)), 3)


def latest_checkpoint(out: Path):
    ckpts = []
    for p in (out / "checkpoints").glob("step_*"):
        suffix = p.name.split("_", 1)[1]
        if suffix.isdigit() and (p / "state.json").exists() and (p / "optimizer.pt").exists() and (p / "adapter").is_dir():
            ckpts.append((int(suffix), p))
    ckpts.sort(key=lambda x: x[0])
    return ckpts[-1][1] if ckpts else None


def fmt_min(seconds: float) -> str:
    return f"{seconds / 60:.1f}m"


def load_eval_puzzles(limit: int) -> list[dict]:
    from .puzzles import benchmark_puzzles, stratified_benchmark_sample

    return stratified_benchmark_sample(benchmark_puzzles(), limit)


def run_inline_eval(out: Path, step: int, args, policy, engine, free_gpu: bool, eval_puzzles: list[dict],
                    kv_label: str = "hf") -> dict | None:
    from .evaluate import summarize

    eval_dir = out / "eval_inline"
    eval_dir.mkdir(parents=True, exist_ok=True)
    t = time.time()
    try:
        prompt_ids = [policy.chat_ids(p["prompt"]) for p in eval_puzzles]
        if free_gpu:
            policy.offload()
        groups = engine.generate_eval(
            prompt_ids,
            temperature=0.6,
            top_p=0.95,
            top_k=20,
            max_tokens=args.eval_max_tokens,
            n=1,
            use_lora=(step > 0),
        )
        graded = []
        for p, samples in zip(eval_puzzles, groups):
            for k, s in enumerate(samples):
                g = grade_sample(s.text, p["answers"])
                graded.append({
                    "puzzle_id": p["puzzle_id"],
                    "sample": k,
                    "mode": p["mode"],
                    "script": p["script"],
                    "direction": p["direction"],
                    "correct": g.correct,
                    "answered": g.answered,
                    "closed": g.closed,
                    "predicted": g.predicted,
                    "reference": p["answers"][0],
                    "output_tokens": len(s.completion_ids),
                    "finish_reason": s.finish_reason,
                    "text": s.text,
                })
        summary = summarize(graded) | {
            "step": step,
            "inline": True,
            "max_tokens": args.eval_max_tokens,
            "kv_cache_dtype": kv_label,
            "minutes": round((time.time() - t) / 60, 1),
        }
        tag = f"step_{step}"
        with open(eval_dir / f"{tag}_generations.jsonl", "w", encoding="utf-8") as f:
            for g in graded:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        (eval_dir / f"{tag}.json").write_text(json.dumps(summary, indent=2))
        print(f"eval_inline {tag} ({summary['puzzles']} puzzles, {args.eval_max_tokens} tok, kv={kv_label}): "
              f"accuracy {summary['accuracy']:.3f} ± {summary['ci95']:.3f} | answered {summary['answered']:.2f} | "
              f"cut off {summary['cut_off']:.2f} | {summary['minutes']:.1f} min", flush=True)
        return summary
    except Exception as exc:  # noqa: BLE001
        print(f"Warning: inline eval at step {step} failed: {exc}", flush=True)
        return None
    finally:
        try:
            engine.sleep()
        except Exception:  # noqa: BLE001
            pass
        if free_gpu:
            policy.onload()


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == 259  # STILL_ACTIVE
            return False
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _acquire_run_lock(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    lock_path = out / ".train.lock"
    if lock_path.exists():
        try:
            pid = int(lock_path.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            pid = 0
        if pid != os.getpid() and _pid_is_alive(pid):
            raise SystemExit(f"Another training process (pid {pid}) is already using {out}")
    tmp = out / f".train.lock.tmp.{os.getpid()}"
    tmp.write_text(str(os.getpid()), encoding="utf-8")
    tmp.replace(lock_path)
    return lock_path


def _release_run_lock(lock_path: Path) -> None:
    try:
        if lock_path.exists() and lock_path.read_text(encoding="utf-8").strip() == str(os.getpid()):
            lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def _archive_previous_run(out: Path) -> Path | None:
    has_ckpt = (out / "checkpoints").exists() and any((out / "checkpoints").glob("step_*"))
    has_adapters = (out / "adapters").exists() and any((out / "adapters").iterdir())
    if not (has_ckpt or has_adapters or any((out / name).exists() for name in ("metrics.jsonl", "samples.jsonl", "eval", "eval_inline"))):
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = out / f"previous-{stamp}"
    n = 1
    while dest.exists():
        dest = out / f"previous-{stamp}-{n}"
        n += 1
    dest.mkdir(parents=True)
    for name in ("metrics.jsonl", "samples.jsonl", "config.json", "eval", "eval_inline"):
        src = out / name
        if src.exists():
            src.rename(dest / name)
    for name in ("checkpoints", "adapters"):
        src = out / name
        if src.exists() and any(src.iterdir()):
            src.rename(dest / name)
    return dest


def save_checkpoint(out: Path, step: int, policy, stream, keep_checkpoints: int) -> Path:
    import torch

    ckpts_dir = out / "checkpoints"
    ck_tmp = ckpts_dir / f".tmp_step_{step}"
    ck = ckpts_dir / f"step_{step}"
    ck_old = ckpts_dir / f".old_step_{step}"
    shutil.rmtree(ck_tmp, ignore_errors=True)
    shutil.rmtree(ck_old, ignore_errors=True)
    ck_tmp.mkdir(parents=True, exist_ok=True)
    policy.save_adapter(ck_tmp / "adapter")
    torch.save(policy.state_dict(), ck_tmp / "optimizer.pt")
    (ck_tmp / "state.json").write_text(json.dumps({"step": step, "stream": stream.state_dict()}))
    if ck.exists():
        ck.rename(ck_old)
    ck_tmp.rename(ck)
    if ck_old.exists():
        shutil.rmtree(ck_old, ignore_errors=True)
    if keep_checkpoints:
        old = sorted(ckpts_dir.glob("step_*"), key=lambda p: int(p.name.split("_")[1]))[:-keep_checkpoints]
        for o in old:
            shutil.rmtree(o, ignore_errors=True)
    return ck


def main(argv=None) -> None:
    args = parse_args(argv)
    if not (0.0 <= args.partial_credit < 1.0):
        raise SystemExit(f"--partial-credit must be in [0, 1), got {args.partial_credit}")
    if args.bucket_floor < 0.0:
        raise SystemExit(f"--bucket-floor must be >= 0, got {args.bucket_floor}")
    if args.shaping_advantage is not None and args.shaping_weight is None:
        raise SystemExit("--shaping-advantage requires --shaping-weight")
    if args.save_every < 0:
        raise SystemExit(f"--save-every must be >= 0, got {args.save_every}")
    out = Path(args.out)
    lock_path = _acquire_run_lock(out)
    try:
        _run_main(args, out)
    finally:
        _release_run_lock(lock_path)


def _run_main(args, out: Path) -> None:
    if args.device == "cuda":
        from . import gpus

        gpus.select(args.gpu)

    import torch

    from .advantages import advantages, split_advantages
    from .grad_ot import scores as ot_scores
    from .grading import similarity
    from .policy import Policy, estimate_uncheckpointed_activation_gib
    from .puzzles import PuzzleStream, WidePuzzleStream, bucket_name
    from .rollout import FORCE_TEXT, EngineDeadError, HFEngine, VLLMEngine

    torch.manual_seed(args.seed)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("PyTorch sees no GPU: check the NVIDIA driver (580 or newer for CUDA 13) with nvidia-smi")
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0) >= (8, 0) else torch.float16  # native bf16 only (RTX 30 series on)
    else:
        dtype = torch.float32

    if args.engine == "vllm" and sys.platform == "win32" and importlib.util.find_spec("vllm") is None:
        raise SystemExit("vLLM only runs on Linux/WSL2. Run inside WSL2 Ubuntu (see README), or pass --engine hf for native Windows CUDA.")
    if args.load_in_4bit:
        if importlib.util.find_spec("bitsandbytes") is None:
            raise SystemExit("4-bit QLoRA (--load-in-4bit) requires bitsandbytes: uv pip install bitsandbytes")
        if args.engine == "vllm" and not args.vllm_quantization:
            raise SystemExit("--load-in-4bit with --engine vllm requires a matching --vllm-quantization (e.g. bitsandbytes) so sampler and trainer use the same quantized base model")

    if args.max_prompt_tokens is None:
        args.max_prompt_tokens = 2048 if args.generator == "v2" else 1280
    if args.max_model_len is None:
        train_need = args.max_new_tokens + (args.answer_tokens + 32 if args.answer_tokens else 0)
        eval_need = args.eval_max_tokens if args.eval_every > 0 else 0
        args.max_model_len = args.max_prompt_tokens + max(train_need, eval_need)
    if args.no_resume:
        archived = _archive_previous_run(out)
        if archived is not None:
            print(f"Moved previous run to {archived}", flush=True)
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    resume = None if args.no_resume else latest_checkpoint(out)
    state = json.loads((resume / "state.json").read_text()) if resume else None
    config = vars(args) | {"resumed_from": str(resume) if resume else None}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    for old_ad in sorted((out / "adapters").glob("step_*"), key=lambda p: int(p.name.split("_")[1])):
        shutil.rmtree(old_ad, ignore_errors=True)
    for tmp_ck in (out / "checkpoints").glob(".tmp_step_*"):
        shutil.rmtree(tmp_ck, ignore_errors=True)
    for old_ck in (out / "checkpoints").glob(".old_step_*"):
        shutil.rmtree(old_ck, ignore_errors=True)

    def _make_vllm_engine():
        sleep = not args.no_vllm_sleep
        trainer_offloads = sleep and not args.load_in_4bit
        mem = args.vllm_memory or (vllm_memory_share() if trainer_offloads else 0.40)
        print(f"vLLM takes {mem:.0%} of the GPU's memory", flush=True)
        kv = args.kv_cache_dtype or ("fp8" if torch.cuda.get_device_capability(0) >= (8, 9) else "auto")
        try:
            eng = VLLMEngine(args.model, max_model_len=args.max_model_len, gpu_memory_utilization=mem, lora_rank=args.lora_r,
                             seed=args.seed, sleep=sleep, enforce_eager=args.enforce_eager, kv_cache_dtype=kv,
                             stop_loops=not args.no_stop_loops, quantization=args.vllm_quantization)
        except Exception:
            if kv.startswith("fp8"):
                print("vLLM failed to start with the fp8 KV cache; run again with --kv-cache-dtype auto", flush=True)
            raise
        return eng, kv

    engine = None
    metrics_f = None
    samples_f = None
    prev_handlers: dict[int, object] = {}
    kv_label = "hf"
    try:
        if args.engine == "vllm":
            engine, kv_label = _make_vllm_engine()
            engine.sleep()  # the trainer loads next, into the memory vLLM gives back
        policy = Policy(args.model, args.device, dtype, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lr=args.lr,
                        warmup_steps=args.warmup_steps, adapter=str(resume / "adapter") if resume else None,
                        grad_checkpointing=not args.no_grad_checkpointing, logit_chunk=args.logit_chunk,
                        sketch_layers=args.ot_layers, sketch_modules=args.ot_modules, temperature=args.temperature,
                        enable_thinking=not args.no_thinking, load_in_4bit=args.load_in_4bit)
        if args.no_grad_checkpointing and args.device == "cuda":
            _check_uncheckpointed_vram(policy.model.config, args.max_model_len, dtype, torch.cuda.mem_get_info()[0])
        if engine is None:
            engine = HFEngine(policy, batch_size=args.hf_batch_size)
        free_gpu = engine.frees_trainer_memory and not args.no_vllm_sleep and not args.load_in_4bit
        force_ids = policy.tok(FORCE_TEXT, add_special_tokens=False)["input_ids"] if (args.answer_tokens and not args.no_thinking) else None
        prior = DEFAULT_MODEL_PASS_RATE if args.model == DEFAULT_MODEL and args.generator == "v1" and not args.no_bucket_prior else None
        options = dict(first_seed=args.first_seed, adaptive=not args.no_adaptive, floor=args.bucket_floor, rng_seed=args.seed, prior=prior)
        if args.generator == "v2":
            def prompt_length(prompt):
                return len(policy.chat_ids(prompt))

            stream = WidePuzzleStream(length=prompt_length, room=args.max_prompt_tokens, **options)
        else:
            stream = PuzzleStream(**options)
        step = 0
        active_adapter: Path | None = (resume / "adapter") if resume else None
        if resume:
            policy.load_state_dict(torch.load(resume / "optimizer.pt", map_location=policy.device, weights_only=False))
            stream.load_state_dict(state["stream"])
            step = state["step"]
            engine.set_adapter(resume / "adapter", step)
            print(f"Resumed from {resume} at step {step}")

        eval_puzzles = load_eval_puzzles(args.eval_limit) if args.eval_every > 0 else None

        stop_requested = False
        saving_checkpoint = False

        def _save_ckpt(s: int) -> Path:
            nonlocal saving_checkpoint
            saving_checkpoint = True
            try:
                return save_checkpoint(out, s, policy, stream, args.keep_checkpoints)
            finally:
                saving_checkpoint = False

        def _on_signal(signum, _frame):
            nonlocal stop_requested
            if stop_requested and not saving_checkpoint:
                raise KeyboardInterrupt
            stop_requested = True
            print(
                "\nStop requested: saving checkpoint and exiting cleanly (finishing the current step if the sampler stays "
                "alive, otherwise saving the last completed step; press Ctrl+C again to stop immediately).",
                flush=True,
            )

        for sig_name in ("SIGINT", "SIGTERM", "SIGHUP"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    prev_handlers[sig] = signal.getsignal(sig)
                    signal.signal(sig, _on_signal)
                except (ValueError, OSError):
                    pass

        metrics_f = open(out / "metrics.jsonl", "a", encoding="utf-8")
        samples_f = open(out / "samples.jsonl", "a", encoding="utf-8")
        recent_adapters: list[Path] = []
        print(f"{args.method}: {args.puzzles_per_step} puzzles x {args.group_size} answers per step, up to {args.max_new_tokens:,} new tokens, model {args.model}")

        last_saved_step = step
        bad_streak = 0
        sampler_restarts = 0
        if args.eval_every > 0 and step == 0 and not (out / "eval_inline" / "step_0.json").exists():
            run_inline_eval(out, 0, args, policy, engine, free_gpu, eval_puzzles, kv_label=kv_label)
        while not stop_requested and (args.steps == 0 or step < args.steps):
            t0 = time.time()
            prev_stream_state = stream.state_dict()
            try:
                puzzles = stream.sample(args.puzzles_per_step)
                prompt_ids = [policy.chat_ids(p["prompt"]) for p in puzzles]
                if free_gpu:
                    policy.offload()
                groups = engine.generate(prompt_ids, args.group_size, args.temperature, args.top_p, args.max_new_tokens,
                                         top_k=args.top_k, force_ids=force_ids, answer_tokens=args.answer_tokens)
                engine.sleep()

                rows = []
                for gi, (p, samples) in enumerate(zip(puzzles, groups)):
                    compare = how_to_compare(p)
                    for s in samples:
                        g = grade_sample(s.text, p["answers"], **compare)
                        sim = similarity(g.predicted, p["answers"], **compare) if (args.partial_credit > 0 and g.answered and not g.correct) else 0.0
                        r_correct, r_shape = reward_parts(g, args.no_answer_reward, s.forced, args.forced_penalty,
                                                          args.partial_credit, sim)
                        rows.append({"group": gi, "puzzle": p, "sample": s, "grade": g, "sim": sim,
                                     "reward": reward_of(g, args.no_answer_reward, s.forced, args.forced_penalty,
                                                         args.partial_credit, sim),
                                     "r_correct": r_correct, "r_shape": r_shape})
                n_rows = len(rows)
                if n_rows and not args.no_sampler_guard:
                    batch_pass = sum(r["grade"].correct for r in rows) / n_rows
                    batch_ans = sum(r["grade"].answered for r in rows) / n_rows
                    batch_loop = sum(r["sample"].finish_reason == "repetition" for r in rows) / n_rows
                    if is_degenerate_step(batch_pass, batch_ans, batch_loop):
                        bad_streak += 1
                        batch_toks = round(statistics.fmean(len(r["sample"].completion_ids) for r in rows))
                        batch_tps = round(sum(len(r["sample"].completion_ids) for r in rows) / max(time.time() - t0, 1e-9))
                        print(
                            f"Warning: degenerate batch after step {step} (streak {bad_streak}/2 | "
                            f"pass {batch_pass:.3f} | answered {batch_ans:.2f} | looped {batch_loop:.2f} | "
                            f"{batch_toks:,} tok | {batch_tps:,} tok/s); skipping update.",
                            flush=True,
                        )
                        if stop_requested:
                            if step > last_saved_step and step > 0:
                                stream.load_state_dict(prev_stream_state)
                                ck = _save_ckpt(step)
                                last_saved_step = step
                                print(f"saved last completed checkpoint {ck}", flush=True)
                            break
                        if bad_streak < 2:
                            continue
                        if args.engine == "vllm" and sampler_restarts < 1:
                            sampler_restarts += 1
                            bad_streak = 0
                            print("Warning: sampler guard restarting vLLM engine (attempt 1/1)...", flush=True)
                            try:
                                engine.close()
                            except Exception:  # noqa: BLE001
                                pass
                            engine = None
                            if args.device == "cuda":
                                torch.cuda.empty_cache()
                            try:
                                engine, kv_label = _make_vllm_engine()
                                engine.sleep()
                                if active_adapter is not None:
                                    engine.set_adapter(active_adapter, step)
                            except KeyboardInterrupt:
                                raise
                            except Exception as exc:
                                last_ckpt = latest_checkpoint(out)
                                hint = (
                                    f"Last good checkpoint preserved at {last_ckpt}; re-run without --no-resume to resume from it."
                                    if last_ckpt else "No checkpoint saved for the bad steps."
                                )
                                raise SystemExit(f"Stopping: sampler output looks corrupted and vLLM restart failed ({exc}). {hint}") from exc
                            continue
                        last_ckpt = latest_checkpoint(out)
                        hint = (
                            f"Last good checkpoint preserved at {last_ckpt}; re-run without --no-resume to resume from it"
                            if last_ckpt else "No checkpoint saved for the bad steps"
                        )
                        after = " after engine restart" if sampler_restarts else ""
                        raise SystemExit(
                            f"Stopping: sampler output looks corrupted (2 consecutive degenerate batches{after}; "
                            f"last batch pass {batch_pass:.3f}, answered {batch_ans:.2f}, looped {batch_loop:.2f}). "
                            f"{hint} (or pass --no-sampler-guard to disable this check)."
                        )
                bad_streak = 0
                if free_gpu:
                    policy.onload()
                t_gen = time.time() - t0
                by_bucket = defaultdict(list)
                for gi, p in enumerate(puzzles):
                    by_bucket[p["bucket"]].append(statistics.fmean(float(r["grade"].correct) for r in rows if r["group"] == gi))
                for b, rates in by_bucket.items():
                    stream.update(b, statistics.fmean(rates))

                t1 = time.time()
                ot_stats = {}
                if args.method == "grad-ot":
                    creative = [r["grade"].correct for r in rows]
                    if any(creative) and not all(creative):
                        sk = torch.stack([policy.sketch(torch.tensor(r["sample"].prompt_ids + r["sample"].completion_ids, device=policy.device),
                                                        len(r["sample"].prompt_ids), dim=args.ot_dim, seed=args.seed, mask=r["sample"].train_mask())
                                          for r in rows])
                        s, ot_stats = ot_scores(sk, creative, [len(r["sample"].completion_ids) for r in rows])
                        bonus = [args.ot_lambda * min(1.0, max(-0.5, si)) if c else 0.0 for si, c in zip(s, creative)]
                        for r, b, si in zip(rows, bonus, s):
                            r["reward"] += b
                            r["r_correct"] += b
                            r["ot_score"] = si
                        ot_stats["ot_bonus_mean"] = round(statistics.fmean(b for b, c in zip(bonus, creative) if c), 4)
                t_sketch = time.time() - t1

                for gi in range(len(puzzles)):
                    members = [r for r in rows if r["group"] == gi]
                    if args.shaping_weight is None:
                        advs = advantages([r["reward"] for r in members], args.advantage)
                    else:
                        advs = split_advantages(
                            [r["r_correct"] for r in members],
                            [r["r_shape"] for r in members],
                            [r["grade"].correct for r in members],
                            args.advantage,
                            args.shaping_weight,
                            args.shaping_advantage,
                        )
                    for r, a in zip(members, advs):
                        r["adv"] = a
                items = [(torch.tensor(r["sample"].prompt_ids + r["sample"].completion_ids, device=policy.device), len(r["sample"].prompt_ids), r["adv"],
                          r["sample"].train_mask()) for r in rows if r["adv"] != 0.0 and r["sample"].completion_ids]
            except BaseException as exc:
                is_user_stop = stop_requested or isinstance(exc, KeyboardInterrupt)
                is_engine_dead = isinstance(exc, EngineDeadError) or type(exc).__name__ == "EngineDeadError"
                if is_user_stop or is_engine_dead:
                    if step > last_saved_step and step > 0:
                        stream.load_state_dict(prev_stream_state)
                        ck = _save_ckpt(step)
                        last_saved_step = step
                        print(f"\nsaved last completed checkpoint {ck}", flush=True)
                    if is_user_stop:
                        print(f"Discarded in-flight step {step + 1} ({exc}); exiting cleanly.", flush=True)
                        break
                    raise SystemExit(f"vLLM engine died: {exc}") from exc
                raise
            t2 = time.time()
            upd = policy.update(
                items,
                kl_coef=args.kl_coef,
                ppo_epochs=args.ppo_epochs,
                mini_batches=args.mini_batches,
                clip_eps_low=args.clip_eps_low,
                clip_eps_high=args.clip_eps_high,
            ) if items else {"stepped": False}
            del items
            t_train = time.time() - t2
            if upd.get("non_finite_loss"):
                raise SystemExit(
                    f"Stopping at step {step + 1}: non-finite loss ({upd.get('pg_loss')}); "
                    "optimizer step skipped and last good checkpoint preserved."
                )

            step += 1
            adapter_dir = out / "adapters" / f"step_{step}"
            policy.save_adapter(adapter_dir)
            active_adapter = adapter_dir
            engine.set_adapter(adapter_dir, step)
            recent_adapters.append(adapter_dir)
            while len(recent_adapters) > 2:  # vLLM loads the newest at the next step; older ones can go
                shutil.rmtree(recent_adapters.pop(0), ignore_errors=True)
            peak_gib = None
            if args.device == "cuda":
                peak_gib = round(torch.cuda.max_memory_allocated() / 2**30, 2)  # the trainer's own peak; vLLM's share is set by --vllm-memory
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.empty_cache()  # give the memory back before vLLM wakes

            n = len(rows)
            lengths = [len(r["sample"].completion_ids) for r in rows]
            forced = [r for r in rows if r["sample"].forced]
            informative = sum(1 for gi in range(len(puzzles)) if any(r["adv"] != 0.0 for r in rows if r["group"] == gi))
            correct_mixed = sum(
                1 for gi in range(len(puzzles))
                if 0 < sum(r["grade"].correct for r in rows if r["group"] == gi) < sum(1 for r in rows if r["group"] == gi)
            )
            wrong_answered = [r for r in rows if r["grade"].answered and not r["grade"].correct]
            mean_pc = (round(statistics.fmean(args.partial_credit * r["sim"] for r in wrong_answered), 4)
                       if (args.partial_credit > 0 and wrong_answered) else None)
            m = {
                "step": step,
                "pass_rate": round(sum(r["grade"].correct for r in rows) / n, 4),
                "answered": round(sum(r["grade"].answered for r in rows) / n, 4),
                "cut_off": round(sum(r["sample"].finish_reason == "length" for r in rows) / n, 4),
                "looped": round(sum(r["sample"].finish_reason == "repetition" for r in rows) / n, 4),
                "forced": round(len(forced) / n, 4),
                "forced_correct": round(sum(r["grade"].correct for r in forced) / len(forced), 4) if forced else None,
                "mean_partial_credit": mean_pc,
                "mean_tokens": round(statistics.fmean(lengths)),
                "informative_groups": informative,
                "correct_mixed_groups": correct_mixed,
                "groups": len(puzzles),
                "by_bucket": {bucket_name(b): round(statistics.fmean(v), 3) for b, v in sorted(by_bucket.items())},
                "bucket_pass_ema": {bucket_name(b): (None if p is None else round(p, 3)) for b, p in stream.pass_rate.items()},
                "seconds": {"generate": round(t_gen), "sketch": round(t_sketch), "train": round(t_train), "total": round(time.time() - t0)},
                "generated_tokens": sum(lengths),
                "tokens_per_second": round(sum(lengths) / max(t_gen, 1e-9)),
                "trainer_peak_gib": peak_gib,
                **{k: v for k, v in upd.items()},
                **ot_stats,
            }
            metrics_f.write(json.dumps(m) + "\n")
            metrics_f.flush()
            line = (f"step {step} | pass {m['pass_rate']:.3f} | answered {m['answered']:.2f} | cut off {m['cut_off']:.2f} | "
                    + (f"looped {m['looped']:.2f} | " if m["looped"] else "")
                    + (f"forced right {m['forced_correct']:.2f} | " if forced else "")
                    + (f"pc {mean_pc:.3f} | " if mean_pc is not None else "")
                    + f"{m['mean_tokens']:,} tok | informative {informative}/{len(puzzles)} (correct-mixed {correct_mixed})")
            if upd.get("stepped"):
                gn_str = f"{upd['grad_norm']:.3f}" if upd.get("grad_norm") is not None else "non-finite"
                line += f" | pg {upd['pg_loss']:+.4f} | nll {upd['mean_nll']:.2f} | gnorm {gn_str}"
            elif upd.get("non_finite_grad"):
                line += " | skipped (non-finite grad)"
            if ot_stats:
                line += f" | W1 {ot_stats['ot_w1']:.3f} dcos {ot_stats['ot_dcos']:+.3f}"
            line += (f" | gen {fmt_min(t_gen)} ({m['tokens_per_second']:,} tok/s) train {fmt_min(t_train)}"
                     + (f" sketch {fmt_min(t_sketch)}" if t_sketch > 1 else ""))
            print(line, flush=True)

            if step == 1 or step % 10 == 0:  # a few answers to read
                for r in rows[: args.group_size]:
                    samples_f.write(json.dumps({"step": step, "bucket": bucket_name(r["puzzle"]["bucket"]), "reward": r["reward"], "adv": r["adv"],
                                                "reference": r["puzzle"]["answers"][0], "predicted": r["grade"].predicted,
                                                "finish_reason": r["sample"].finish_reason, "forced": r["sample"].forced,
                                                "text": r["sample"].text[-6000:]}, ensure_ascii=False) + "\n")
                samples_f.flush()

            saved_this_step = False
            if (args.save_every > 0 and step % args.save_every == 0) or (args.steps and step == args.steps) or stop_requested:
                ck = _save_ckpt(step)
                last_saved_step = step
                print(f"saved checkpoint {ck}", flush=True)
                saved_this_step = True

            if args.eval_every > 0 and step % args.eval_every == 0 and not stop_requested:
                run_inline_eval(out, step, args, policy, engine, free_gpu, eval_puzzles, kv_label=kv_label)

            if stop_requested:
                if not saved_this_step:
                    ck = _save_ckpt(step)
                    last_saved_step = step
                    print(f"saved checkpoint {ck}", flush=True)
                break
    finally:
        for sig, h in prev_handlers.items():
            try:
                signal.signal(sig, h)
            except (ValueError, OSError):
                pass
        if metrics_f is not None:
            metrics_f.close()
        if samples_f is not None:
            samples_f.close()
        if engine is not None:
            engine.close()


if __name__ == "__main__":
    sys.exit(main())
