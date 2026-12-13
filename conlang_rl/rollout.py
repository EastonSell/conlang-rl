"""Sampling answers: vLLM with the newest LoRA adapter hot-loaded each step, or plain transformers (tests, CPU)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Sample:
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    finish_reason: str  # "stop", or "length" when cut off at max_tokens


def vllm_dtype() -> str:
    """bf16 where the GPU has it (RTX 30 series and newer), fp16 otherwise (RTX 20 series, T4)."""
    import torch

    return "bfloat16" if torch.cuda.get_device_capability(0) >= (8, 0) else "half"


class VLLMEngine:
    def __init__(self, model: str, *, max_model_len: int, gpu_memory_utilization: float, lora_rank: int, seed: int,
                 sleep: bool, enforce_eager: bool = False):
        dtype = vllm_dtype()
        if dtype == "half":
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # as on the Kaggle T4s
        from vllm import LLM

        self.llm = LLM(
            model=model, dtype=dtype, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
            enable_lora=True, max_lora_rank=lora_rank, max_loras=1, seed=seed, enable_prefix_caching=True,
            enable_sleep_mode=sleep, enforce_eager=enforce_eager,
        )
        self.sleep_enabled, self.asleep, self.lora = sleep, False, None

    def set_adapter(self, path, version: int) -> None:
        from vllm.lora.request import LoRARequest

        self.lora = LoRARequest(f"policy-{version}", version, str(path))

    def sleep(self) -> None:
        """Free vLLM's GPU memory (weights to CPU, KV cache dropped) while the trainer runs."""
        if self.sleep_enabled and not self.asleep:
            self.llm.sleep(level=1)
            self.asleep = True

    def wake(self) -> None:
        if self.asleep:
            self.llm.wake_up()
            self.asleep = False

    def generate(self, prompt_ids: list[list[int]], n: int, temperature: float, top_p: float, max_tokens: int) -> list[list[Sample]]:
        from vllm import SamplingParams

        self.wake()
        params = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens)
        prompts = [{"prompt_token_ids": ids} for ids in prompt_ids]
        outs = self.llm.generate(prompts, params, lora_request=self.lora, use_tqdm=False)
        return [[Sample(list(ids), list(c.token_ids), c.text, c.finish_reason or "stop") for c in o.outputs] for o, ids in zip(outs, prompt_ids)]


class HFEngine:
    """Sampling with transformers on the policy itself: slow, for tests and machines without vLLM."""

    def __init__(self, policy):
        self.policy = policy

    def set_adapter(self, path, version: int) -> None:  # the policy is the live model already
        pass

    def sleep(self) -> None:
        pass

    def wake(self) -> None:
        pass

    def generate(self, prompt_ids: list[list[int]], n: int, temperature: float, top_p: float, max_tokens: int) -> list[list[Sample]]:
        import torch

        model, tok = self.policy.model, self.policy.tok
        eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id} - {None}
        model.eval()
        groups = []
        try:
            for ids in prompt_ids:
                x = torch.tensor([ids] * n, device=self.policy.device)
                with torch.no_grad():
                    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=True, temperature=temperature,
                                         top_p=top_p, top_k=0, max_new_tokens=max_tokens, use_cache=True,
                                         eos_token_id=sorted(eos), pad_token_id=sorted(eos)[0])
                samples = []
                for row in out[:, len(ids):].tolist():
                    cut = next((i + 1 for i, t in enumerate(row) if t in eos), None)
                    comp = row[:cut] if cut else row
                    text = tok.decode([t for t in comp if t not in eos], skip_special_tokens=False)
                    samples.append(Sample(list(ids), comp, text, "stop" if cut else "length"))
                groups.append(samples)
        finally:
            model.train()
        return groups
