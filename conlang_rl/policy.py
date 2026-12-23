"""The policy: the model with a trainable LoRA adapter, its log-probabilities, gradient sketches and updates."""
from __future__ import annotations

import importlib.util
import math
import torch
from torch.utils.checkpoint import checkpoint

from .grad_ot import countsketch
from .models import split_model

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
SKETCH_MODULES = {"attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "all": LORA_TARGETS}


def _chunk_logprobs(hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    logits = torch.nn.functional.linear(hidden, weight).float()
    if temperature != 1.0:
        logits = logits / temperature
    return -torch.nn.functional.cross_entropy(logits, targets, reduction="none")


def _fused_attention_works(device: torch.device, dtype: torch.dtype) -> bool:
    """Whether SDPA runs forward and backward with the math kernel switched off."""
    q = torch.randn(1, 16, 64, 128, device=device, dtype=dtype, requires_grad=True)
    try:
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True).sum().backward()
        return True
    except RuntimeError:
        return False


def _find_decoder_and_layers(inner):
    """Locate (decoder, layers, lm_head) across Qwen/Llama/Mistral/Gemma causal LMs."""
    lm_head = getattr(inner, "lm_head", None) or inner.get_output_embeddings()
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "model"):
        decoder = inner.language_model.model
        layers = getattr(decoder, "layers", None)
    elif hasattr(inner, "model") and hasattr(inner.model, "layers"):
        decoder = inner.model
        layers = inner.model.layers
    else:
        raise AttributeError(f"Cannot locate decoder layers on {type(inner).__name__}")
    if layers is None:
        raise AttributeError(f"Cannot locate decoder layers on {type(inner).__name__}")
    if lm_head is None:
        raise AttributeError(f"Cannot locate lm_head on {type(inner).__name__}")
    if getattr(lm_head, "bias", None) is not None:
        raise ValueError("Models with a biased lm_head are not supported (log-probabilities use lm_head.weight only)")
    for obj in (inner, decoder):
        if getattr(getattr(obj, "config", None), "final_logit_softcapping", None):
            raise ValueError("Models with final_logit_softcapping are not supported (log-probabilities use lm_head.weight only)")
    return decoder, list(layers), lm_head


def estimate_uncheckpointed_activation_gib(config, seq_len: int, dtype: torch.dtype) -> float:
    """Rough peak activation VRAM (GiB) for one uncheckpointed backward pass at `seq_len`."""
    cfg = getattr(config, "text_config", config)
    n_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    inter = int(getattr(cfg, "intermediate_size", 4 * hidden) or (4 * hidden))
    elem_bytes = torch.tensor([], dtype=dtype).element_size()
    bytes_est = n_layers * seq_len * (14 * hidden + 4.5 * inter) * elem_bytes
    return round(bytes_est / 2**30, 2)


class Policy:
    def __init__(self, model_name: str, device: str, dtype: torch.dtype, *, lora_r: int = 32, lora_alpha: int = 64,
                 lr: float = 1e-5, warmup_steps: int = 3, adapter: str | None = None, grad_checkpointing: bool = True,
                 logit_chunk: int = 512, sketch_layers: int = 4, sketch_modules: str = "attn", temperature: float = 1.0,
                 enable_thinking: bool = True, load_in_4bit: bool = False):
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device, self.dtype, self.logit_chunk = torch.device(device), dtype, logit_chunk
        self.temperature = temperature  # log-probabilities of the distribution answers are sampled from
        self.enable_thinking = enable_thinking
        self.load_in_4bit = load_in_4bit
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # Never the math attention kernel: it stores the whole attention matrix and runs out of memory on long
            # answers. Flash and memory-efficient kernels lack grouped-query support on some GPUs, so transformers
            # expands the key/value heads itself instead of asking SDPA for GQA (as in the fine-tuning notebooks).
            import transformers.integrations.sdpa_attention as sdpa_integration

            sdpa_integration.use_gqa_in_sdpa = lambda *args, **kwargs: False
            torch.backends.cuda.enable_math_sdp(False)
            if not _fused_attention_works(self.device, dtype):
                torch.backends.cuda.enable_math_sdp(True)
                print("No fused attention kernel for this GPU and dtype: using the math kernel, which needs more memory on long answers")
        repo, revision = split_model(model_name)
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        load_kwargs: dict = {"dtype": dtype, "attn_implementation": "sdpa"}
        if load_in_4bit:
            if importlib.util.find_spec("bitsandbytes") is None:
                raise SystemExit("4-bit QLoRA (--load-in-4bit) requires bitsandbytes: uv pip install bitsandbytes")
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
            load_kwargs["device_map"] = {"": self.device}
        base = AutoModelForCausalLM.from_pretrained(repo, revision=revision, **load_kwargs)
        base.config.use_cache = False
        if not load_in_4bit:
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
        self.decoder, self._layers, self.lm_head = _find_decoder_and_layers(inner)
        names = SKETCH_MODULES[sketch_modules]
        if load_in_4bit:
            self.sketch_weights = [
                p
                for layer in self._layers[-sketch_layers:]
                for name, module in layer.named_modules()
                if name.rsplit(".", 1)[-1] in names and hasattr(module, "lora_A")
                for p in module.parameters() if p.requires_grad
            ]
        else:
            self.sketch_weights = [
                module.base_layer.weight
                for layer in self._layers[-sketch_layers:]
                for name, module in layer.named_modules()
                if name.rsplit(".", 1)[-1] in names and hasattr(module, "base_layer")
            ]
        self.frozen = [p for p in self.model.parameters() if not p.requires_grad]
        self._host: list[torch.Tensor] | None = None  # CPU copies of the frozen weights, made at the first offload
        self.offloaded = False
        opt_kw = {"lr": lr, "betas": (0.9, 0.99), "weight_decay": 0.0}
        if self.device.type == "cuda" and not load_in_4bit:
            try:
                self.opt = torch.optim.AdamW(self.params, fused=True, **opt_kw)
            except (TypeError, RuntimeError):
                self.opt = torch.optim.AdamW(self.params, **opt_kw)
        else:
            self.opt = torch.optim.AdamW(self.params, **opt_kw)
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min(1.0, (s + 1) / max(1, warmup_steps)))
        self.scaler = torch.amp.GradScaler("cuda") if dtype == torch.float16 else None

    def offload(self) -> None:
        """Move the frozen base weights to CPU memory so vLLM can use the GPU while it samples. They never change, so
        the CPU copy is made once and moving them back is one copy per step. The adapter and optimizer state stay."""
        if self.device.type != "cuda" or self.offloaded or self.load_in_4bit:
            return
        if self._host is None:
            self._host = []
            for p in self.frozen:
                try:
                    h = torch.empty(p.shape, dtype=p.dtype, pin_memory=True)  # pinned: about twice as fast to copy back
                except RuntimeError:
                    h = torch.empty(p.shape, dtype=p.dtype)
                self._host.append(h.copy_(p.data))
        for p, h in zip(self.frozen, self._host):
            p.data = h
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        self.offloaded = True

    def onload(self) -> None:
        if not self.offloaded:
            return
        for p, h in zip(self.frozen, self._host):
            p.data = h.to(self.device, non_blocking=True)
        torch.cuda.synchronize(self.device)
        self.offloaded = False

    def chat_ids(self, prompt: str) -> list[int]:
        """The puzzle as one user message (with thinking enabled by default when supported)."""
        msgs = [{"role": "user", "content": prompt}]
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=self.enable_thinking)
        except TypeError:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def completion_logprobs(self, ids: torch.Tensor, n_prompt: int) -> torch.Tensor:
        """Log-probability of each completion token at the sampling temperature; logits are made a chunk at a time,
        never for the whole sequence."""
        hidden = self.decoder(input_ids=ids[None]).last_hidden_state[0, n_prompt - 1:-1]
        targets = ids[n_prompt:]
        weight, c = self.lm_head.weight, self.logit_chunk
        if torch.is_grad_enabled():
            parts = [checkpoint(_chunk_logprobs, hidden[i:i + c], weight, targets[i:i + c], self.temperature, use_reentrant=False)
                     for i in range(0, len(targets), c)]
        else:
            parts = [_chunk_logprobs(hidden[i:i + c], weight, targets[i:i + c], self.temperature) for i in range(0, len(targets), c)]
        return torch.cat(parts)

    def sketch(self, ids: torch.Tensor, n_prompt: int, dim: int = 512, seed: int = 0, mask: torch.Tensor | None = None) -> torch.Tensor:
        """u(y): the CountSketched gradient of the mean completion log-probability (over the tokens in mask) with
        respect to the top layers' projection weights, on the unit sphere (CPU)."""
        if len(ids) <= n_prompt:
            return torch.zeros(dim, dtype=torch.float32)
        flags = [p.requires_grad for p in self.params]
        for p in self.params:
            p.requires_grad_(False)
        for w in self.sketch_weights:
            w.requires_grad_(True)
        try:
            logp = self.completion_logprobs(ids, n_prompt)
            if mask is not None:
                mask = mask.to(device=logp.device, dtype=logp.dtype)  # Sample.train_mask() is made on the CPU
            mean = logp.mean() if mask is None else (logp * mask).sum() / mask.sum().clamp_min(1.0)
            grads = torch.autograd.grad(mean * 256.0, self.sketch_weights)  # scaled so fp16 grads do not underflow
        finally:
            for w in self.sketch_weights:
                w.requires_grad_(False)
            for p, f in zip(self.params, flags):
                p.requires_grad_(f)
        u = countsketch(grads, dim, seed)
        del grads
        return (u / u.norm().clamp_min(1e-12)).cpu()

    def _step_optimizer(self, max_grad_norm: float) -> tuple[float, bool]:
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
        self.opt.zero_grad(set_to_none=True)
        return grad_norm, stepped

    def update(self, items: list[tuple], kl_coef: float = 0.0, max_grad_norm: float = 1.0,
               ppo_epochs: int = 1, mini_batches: int = 1,
               clip_eps_low: float = 0.2, clip_eps_high: float = 0.28) -> dict:
        """One RL update on (ids, n_prompt, advantage[, mask]) items: DAPO token-level policy gradient (with
        asymmetric PPO/DAPO clipping when ppo_epochs > 1 or mini_batches > 1), plus optional k3 KL to the base model."""
        norm_items: list[tuple[torch.Tensor, int, float, torch.Tensor | None, float]] = []
        for it in items:
            ids, n_prompt, adv = it[0], it[1], float(it[2])
            mask = it[3].to(ids.device, torch.float32) if len(it) > 3 and it[3] is not None else None
            active = float(mask.sum()) if mask is not None else float(len(ids) - n_prompt)
            if active > 0:
                norm_items.append((ids, n_prompt, adv, mask, active))
        if not norm_items:
            return {"stepped": False}

        ppo_epochs = max(1, int(ppo_epochs))
        n_mb = max(1, min(int(mini_batches), len(norm_items)))
        use_clip = (ppo_epochs > 1 or n_mb > 1)

        old_logps: list[torch.Tensor] | None = None
        ref_logps: list[torch.Tensor] | None = None
        if use_clip:
            with torch.no_grad():
                old_logps = [self.completion_logprobs(ids, n_prompt).detach() for ids, n_prompt, _, _, _ in norm_items]
                if kl_coef:
                    with self.model.disable_adapter():
                        ref_logps = [self.completion_logprobs(ids, n_prompt).detach() for ids, n_prompt, _, _, _ in norm_items]

        mb_size = (len(norm_items) + n_mb - 1) // n_mb
        pg_sum = kl_sum = nll_sum = approx_kl_sum = 0.0
        clip_num = tok_total = 0.0
        grad_norms: list[float] = []
        any_stepped = False

        self.opt.zero_grad(set_to_none=True)
        for _ in range(ppo_epochs):
            for start in range(0, len(norm_items), mb_size):
                mb_idx = range(start, min(start + mb_size, len(norm_items)))
                mb_tokens = max(1.0, sum(norm_items[i][4] for i in mb_idx))
                for idx in mb_idx:
                    ids, n_prompt, adv, mask, active = norm_items[idx]
                    logp = self.completion_logprobs(ids, n_prompt)
                    with torch.no_grad():
                        nll_tok = -logp.detach()
                        nll_sum += float((nll_tok * mask).sum() if mask is not None else nll_tok.sum())
                        tok_total += active
                    if use_clip:
                        old = old_logps[idx]
                        log_ratio = (logp - old).clamp(-20.0, 20.0)
                        ratio = log_ratio.exp()
                        surr1 = ratio * adv
                        surr2 = ratio.clamp(1.0 - clip_eps_low, 1.0 + clip_eps_high) * adv
                        tok_loss = -torch.minimum(surr1, surr2)
                        with torch.no_grad():
                            if adv > 0:
                                clipped = (ratio > 1.0 + clip_eps_high).float()
                            elif adv < 0:
                                clipped = (ratio < 1.0 - clip_eps_low).float()
                            else:
                                clipped = torch.zeros_like(ratio)
                            clip_num += float((clipped * mask).sum() if mask is not None else clipped.sum())
                            akl = 0.5 * (logp.detach() - old).pow(2)
                            approx_kl_sum += float((akl * mask).sum() if mask is not None else akl.sum())
                    else:
                        tok_loss = -adv * logp
                    loss = ((tok_loss * mask).sum() if mask is not None else tok_loss.sum()) / mb_tokens
                    pg_sum += float(loss.detach())
                    if kl_coef:
                        if ref_logps is not None:
                            ref = ref_logps[idx]
                        else:
                            with torch.no_grad(), self.model.disable_adapter():
                                ref = self.completion_logprobs(ids, n_prompt)
                        d = (ref - logp).clamp(-20.0, 20.0) if use_clip else (ref - logp)
                        k3 = d.exp() - d - 1
                        kl = (k3 if mask is None else k3 * mask).sum() / mb_tokens
                        kl_sum += float(kl.detach())
                        loss = loss + kl_coef * kl
                    loss_val = float(loss.detach())
                    if not math.isfinite(loss_val):
                        self.opt.zero_grad(set_to_none=True)
                        return {
                            "pg_loss": loss_val,
                            "kl": kl_sum,
                            "grad_norm": float("nan"),
                            "stepped": False,
                            "non_finite_loss": True,
                            "lr": self.sched.get_last_lr()[0],
                            "mean_nll": round(nll_sum / max(1.0, tok_total), 4),
                        }
                    (self.scaler.scale(loss) if self.scaler else loss).backward()
                    del logp, loss
                gn, stepped = self._step_optimizer(max_grad_norm)
                grad_norms.append(gn)
                any_stepped = any_stepped or stepped

        n_steps = max(1, len(grad_norms))
        if any_stepped:
            self.sched.step()
        mean_gn = sum(grad_norms) / n_steps
        gn_finite = math.isfinite(mean_gn)
        out = {
            "pg_loss": pg_sum / n_steps,
            "kl": kl_sum / n_steps,
            "grad_norm": mean_gn if gn_finite else None,
            "stepped": any_stepped,
            "lr": self.sched.get_last_lr()[0],
            "mean_nll": round(nll_sum / max(1.0, tok_total), 4),
        }
        if not gn_finite:
            out["non_finite_grad"] = True
        if not (math.isfinite(pg_sum) and math.isfinite(kl_sum)):
            out["non_finite_loss"] = True
        if use_clip:
            out["clip_frac"] = round(clip_num / max(1.0, tok_total), 4)
            out["approx_kl"] = round(approx_kl_sum / max(1.0, tok_total), 6)
        return out

    def save_adapter(self, path) -> None:
        self.model.save_pretrained(str(path))

    def state_dict(self) -> dict:
        return {"opt": self.opt.state_dict(), "sched": self.sched.state_dict(), "scaler": self.scaler.state_dict() if self.scaler else None}

    def load_state_dict(self, s: dict) -> None:
        self.opt.load_state_dict(s["opt"])
        self.sched.load_state_dict(s["sched"])
        if self.scaler and s.get("scaler"):
            self.scaler.load_state_dict(s["scaler"])
