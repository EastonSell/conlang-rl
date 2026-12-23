"""Supervised fine-tuning of a new LoRA adapter on worked solutions (python -m conlang_rl.worked writes them).

    python -m conlang_rl.sft --data data/worked.jsonl --out runs/sft-1
    python -m conlang_rl.evaluate --fresh 240 --adapter runs/sft-1/checkpoints/step_N/adapter --out runs/sft-1/fresh
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from .models import DEFAULT_MODEL


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="JSON lines with 'prompt' and 'completion'")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="starting model: repo, repo@version or folder")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16, help="examples per optimizer step (one forward pass each)")
    ap.add_argument("--lr", type=float, default=1e-4, help="peak; cosine decay to zero after the warmup")
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--holdout", type=int, default=96, help="examples kept out of training to measure the loss on")
    ap.add_argument("--max-tokens", type=int, default=4096, help="longer examples are left out")
    ap.add_argument("--save-every", type=int, default=0, help="also save every N steps (0: only at the end)")
    ap.add_argument("--grad-checkpointing", action="store_true", help="less GPU memory, slower")
    ap.add_argument("--gpu", default="largest", help="largest, smallest, or an nvidia-smi index")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def encode(policy, row: dict) -> tuple[list[int], int]:
    """An example's tokens, and how many of them are the prompt (which is not trained on)."""
    prompt = policy.chat_ids(row["prompt"])
    return prompt + policy.tok(row["completion"] + "<|im_end|>", add_special_tokens=False)["input_ids"], len(prompt)


def main(argv=None) -> None:
    args = parse_args(argv)
    if (args.out / "metrics.jsonl").exists():
        raise SystemExit(f"{args.out} already holds a run; choose another --out")
    if args.device == "cuda":
        from . import gpus

        gpus.select(args.gpu)
    import torch

    from .policy import Policy

    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    torch.manual_seed(args.seed)
    policy = Policy(args.model, args.device, dtype, lora_r=args.lora_r, lora_alpha=args.lora_alpha, lr=args.lr,
                    grad_checkpointing=args.grad_checkpointing)
    with open(args.data, encoding="utf-8") as f:
        examples = [encode(policy, json.loads(line)) for line in f if line.strip()]
    total = len(examples)
    examples = [e for e in examples if len(e[0]) <= args.max_tokens]
    rng = random.Random(args.seed)
    rng.shuffle(examples)
    held, train = examples[:args.holdout], examples[args.holdout:]
    per_epoch = len(train) // args.batch_size
    steps = per_epoch * args.epochs
    if not steps:
        raise SystemExit(f"{len(train)} training examples do not fill one batch of {args.batch_size}")
    policy.sched = torch.optim.lr_scheduler.LambdaLR(policy.opt, lambda s: min(
        (s + 1) / max(1, args.warmup_steps), 0.5 * (1 + math.cos(math.pi * s / steps))))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), indent=2, default=str))
    print(f"{len(train):,} examples ({total - len(examples)} too long), {len(held)} held out, {steps} steps", flush=True)

    def nll(example) -> torch.Tensor:
        ids, n_prompt = example
        return -policy.completion_logprobs(torch.tensor(ids, device=policy.device), n_prompt).sum()

    def held_out_loss() -> float:
        with torch.no_grad():
            return sum(float(nll(e)) for e in held) / max(1, sum(len(ids) - n for ids, n in held))

    def save(step: int) -> None:
        policy.save_adapter(args.out / "checkpoints" / f"step_{step}" / "adapter")

    with open(args.out / "metrics.jsonl", "w", encoding="utf-8") as log:
        def record(**values) -> None:
            log.write(json.dumps(values) + "\n")
            log.flush()

        record(step=0, held_out_loss=held_out_loss())
        started, step = time.time(), 0
        for _ in range(args.epochs):
            rng.shuffle(train)
            for b in range(per_epoch):
                batch = train[b * args.batch_size:(b + 1) * args.batch_size]
                tokens = sum(len(ids) - n for ids, n in batch)
                loss = 0.0
                for example in batch:
                    part = nll(example) / tokens
                    if not torch.isfinite(part):
                        raise SystemExit(f"Stopping at step {step + 1}: non-finite loss")
                    part.backward()
                    loss += float(part.detach())
                lr = policy.sched.get_last_lr()[0]
                grad_norm, stepped = policy._step_optimizer(1.0)
                policy.sched.step()
                step += 1
                record(step=step, loss=loss, grad_norm=grad_norm, lr=lr, stepped=stepped, minutes=(time.time() - started) / 60)
                if step % 10 == 0 or step == steps:
                    print(f"step {step}/{steps} | loss {loss:.4f} | gnorm {grad_norm:.2f} | {(time.time() - started) / 60:.1f} min", flush=True)
                if step == steps or (args.save_every and step % args.save_every == 0):
                    save(step)
                    value = held_out_loss()
                    record(step=step, held_out_loss=value)
                    print(f"saved step {step} | held-out loss {value:.4f}", flush=True)


if __name__ == "__main__":
    main()
