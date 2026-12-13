"""The policy: the model with a trainable LoRA adapter, its log-probabilities, gradient sketches and updates."""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from .grad_ot import countsketch

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SKETCH_MODULES = {"attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "all": LORA_TARGETS}


def _chunk_logprobs(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = torch.nn.functional.linear(hidden, weight).float()
    return logits.log_softmax(-1).gather(-1, targets[:, None]).squeeze(-1)


def _fused_attention_works(device: torch.device, dtype: torch.dtype) -> bool:
    """Whether SDPA runs forward and backward with the math kernel switched off."""
    q = torch.randn(1, 16, 64, 128, device=device, dtype=dtype, requires_grad=True)
    try:
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
        return True
    except RuntimeError:
        return False


class Policy:
    def __init__(self, model_name: str, device: str, dtype: torch.dtype, *, lora_r: int = 32, lora_alpha: int = 64,
                 lr: float = 1e-5, warmup_steps: int = 3, adapter: str | None = None, grad_checkpointing: bool = True,
                 logit_chunk: int = 512, sketch_layers: int = 4, sketch_modules: str = "attn"):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device, self.dtype, self.logit_chunk = torch.device(device), dtype, logit_chunk
        if self.device.type == "cuda":
            # Never the math attention kernel: it stores the whole attention matrix and runs out of memory on long
            # answers. Flash and memory-efficient kernels lack grouped-query support on some GPUs, so transformers
            # expands the key/value heads itself instead of asking SDPA for GQA (as in the fine-tuning notebooks).
            import transformers.integrations.sdpa_attention as sdpa_integration

            sdpa_integration.use_gqa_in_sdpa = lambda *args, **kwargs: False
            torch.backends.cuda.enable_math_sdp(False)
            if not _fused_attention_works(self.device, dtype):
                torch.backends.cuda.enable_math_sdp(True)
                print("No fused attention kernel for this GPU and dtype: using the math kernel, which needs more memory on long answers")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        base = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, attn_implementation="sdpa")
        base.config.use_cache = False
        base.to(self.device)
        if grad_checkpointing:
            if hasattr(base, "activation_checkpointing_enable"):  # transformers 5.2x name
                base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            else:
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if adapter:
            self.model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
        else:
            config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, target_modules=list(LORA_TARGETS), task_type="CAUSAL_LM")
            self.model = get_peft_model(base, config)
        self.model.train()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        inner = self.model.get_base_model()
        self.decoder, self.lm_head = inner.model, inner.lm_head
        names = SKETCH_MODULES[sketch_modules]
        self.sketch_weights = [
            module.base_layer.weight
            for layer in self.decoder.layers[-sketch_layers:]
            for name, module in layer.named_modules()
            if name.rsplit(".", 1)[-1] in names and hasattr(module, "base_layer")
        ]
        self.opt = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.99), weight_decay=0.0)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / max(1, warmup_steps)))
        self.scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None

    def chat_ids(self, prompt: str) -> list[int]:
        """The puzzle as one user message, thinking on: what the benchmark sends."""
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def completion_logprobs(self, ids: torch.Tensor, n_prompt: int) -> torch.Tensor:
        """Log-probability of each completion token; logits are made a chunk at a time, never for the whole sequence."""
        hidden = self.decoder(input_ids=ids[None]).last_hidden_state[0, n_prompt - 1:-1]
        targets = ids[n_prompt:]
        weight, c = self.lm_head.weight, self.logit_chunk
        if torch.is_grad_enabled():
            parts = [checkpoint(_chunk_logprobs, hidden[i:i + c], weight, targets[i:i + c], use_reentrant=False) for i in range(0, len(targets), c)]
        else:
            parts = [_chunk_logprobs(hidden[i:i + c], weight, targets[i:i + c]) for i in range(0, len(targets), c)]
        return torch.cat(parts)

    def sketch(self, ids: torch.Tensor, n_prompt: int, dim: int = 512, seed: int = 0) -> torch.Tensor:
        """u(y): the CountSketched gradient of the mean completion log-probability with respect to the top layers'
        projection weights, on the unit sphere (CPU)."""
        flags = [p.requires_grad for p in self.params]
        for p in self.params:
            p.requires_grad_(False)
        for w in self.sketch_weights:
            w.requires_grad_(True)
        try:
            logp = self.completion_logprobs(ids, n_prompt)
            grads = torch.autograd.grad(logp.mean() * 256.0, self.sketch_weights)  # scaled so fp16 grads do not underflow
        finally:
            for w in self.sketch_weights:
                w.requires_grad_(False)
            for p, f in zip(self.params, flags):
                p.requires_grad_(f)
        u = countsketch(grads, dim, seed)
        del grads
        return (u / u.norm().clamp_min(1e-12)).cpu()

    def update(self, items: list[tuple[torch.Tensor, int, float]], kl_coef: float = 0.0, max_grad_norm: float = 1.0) -> dict:
        """One optimizer step on (ids, n_prompt, advantage) items: the policy-gradient loss summed over completion
        tokens and divided by their total count (DAPO's token-level average), plus an optional k3 KL to the starting
        model (the adapter switched off)."""
        total = sum(len(ids) - n for ids, n, _ in items)
        self.opt.zero_grad(set_to_none=True)
        pg_sum = kl_sum = 0.0
        for ids, n_prompt, adv in items:
            logp = self.completion_logprobs(ids, n_prompt)
            loss = -adv * logp.sum() / total
            pg_sum += float(loss.detach())
            if kl_coef:
                with torch.no_grad(), self.model.disable_adapter():
                    ref = self.completion_logprobs(ids, n_prompt)
                d = ref - logp
                kl = (d.exp() - d - 1).sum() / total
                kl_sum += float(kl.detach())
                loss = loss + kl_coef * kl
            (self.scaler.scale(loss) if self.scaler else loss).backward()
            del logp, loss
        if self.scaler:
            self.scaler.unscale_(self.opt)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.params, max_grad_norm))
        stepped = True
        if self.scaler:
            scale = self.scaler.get_scale()
            self.scaler.step(self.opt)
            self.scaler.update()
            stepped = self.scaler.get_scale() >= scale  # the scaler skips the step on inf/nan gradients
        elif torch.isfinite(torch.tensor(grad_norm)):
            self.opt.step()
        else:
            stepped = False
        self.sched.step()
        self.opt.zero_grad(set_to_none=True)
        return {"pg_loss": pg_sum, "kl": kl_sum, "grad_norm": grad_norm, "stepped": stepped, "lr": self.sched.get_last_lr()[0]}

    def save_adapter(self, path) -> None:
        self.model.save_pretrained(str(path))

    def state_dict(self) -> dict:
        return {"opt": self.opt.state_dict(), "sched": self.sched.state_dict(), "scaler": self.scaler.state_dict() if self.scaler else None}

    def load_state_dict(self, s: dict) -> None:
        self.opt.load_state_dict(s["opt"])
        self.sched.load_state_dict(s["sched"])
        if self.scaler and s.get("scaler"):
            self.scaler.load_state_dict(s["scaler"])
