"""Sampling answers: vLLM with the newest LoRA adapter hot-loaded each step, or plain transformers (tests, CPU).

An answer still reasoning at the token limit can be made to answer: the engine appends a short "out of time" line
that closes the reasoning and samples a brief reply after it, so the answer can be graded instead of wasted.
"""
from __future__ import annotations

import contextlib
import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

from .models import split_model

FORCE_TEXT = "\n\nI am out of time, so I will give my best answer now.\n</think>\n\n"


@dataclass
class Sample:
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    finish_reason: str  # "stop"; "length" when cut off at max_tokens; "repetition" when stopped for looping
    forced_at: int | None = None  # where the inserted FORCE_TEXT tokens start in completion_ids
    n_forced: int = 0  # how many inserted tokens; they are not the model's and are left out of training

    @property
    def forced(self) -> bool:
        return self.forced_at is not None

    def train_mask(self):
        """1.0 for the completion tokens the model sampled, 0.0 for the inserted ones (None when nothing was inserted)."""
        if not self.forced:
            return None
        import torch

        m = torch.ones(len(self.completion_ids))
        m[self.forced_at:self.forced_at + self.n_forced] = 0.0
        return m


LOOP_FINISH = "repetition"  # vLLM's finish reason when it stops an answer repeating itself


# Where the NVIDIA driver's libcuda lives: WSL2 first, then the usual Linux places.
LIBCUDA = ("/usr/lib/wsl/lib/libcuda.so", "/usr/lib/wsl/lib/libcuda.so.1", "/usr/lib/x86_64-linux-gnu/libcuda.so",
           "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib64/libcuda.so.1")


def _link_folder(cuda_home: Path | None) -> Path | None:
    """A folder with unversioned libcudart.so and libcuda.so links: the kernel build links with -lcudart -lcuda, and
    the pip CUDA packages and the driver ship only versioned names."""
    links = {}
    if cuda_home:
        rt = sorted((cuda_home / "lib").glob("libcudart.so*"))
        if rt:
            links["libcudart.so"] = rt[-1]
    drv = next((Path(c) for c in LIBCUDA if Path(c).exists()), None)
    if drv:
        links["libcuda.so"] = drv
    if not links:
        return None
    folder = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "conlang-rl" / "cuda-links"
    folder.mkdir(parents=True, exist_ok=True)
    for name, target in links.items():
        link = folder / name
        if link.is_symlink() and Path(os.readlink(link)) != target:
            link.unlink()
        if not link.exists() and not link.is_symlink():
            link.symlink_to(target)
    return folder


def cuda_tools_for_jit() -> dict:
    """Environment for kernels compiled on first use (FlashInfer's fp8 KV-cache attention): CUDA_HOME at the nvcc that
    the pip CUDA packages put next to the installed packages, the venv's bin folder (ninja) on PATH, and LIBRARY_PATH
    at unversioned links to the CUDA runtime and driver. Set together or not at all: with CUDA_HOME but no ninja, vLLM
    tries to build kernels and fails even without fp8."""
    env = {}
    cuda_home = Path(os.environ["CUDA_HOME"]) if os.environ.get("CUDA_HOME") else None
    if cuda_home is None:
        for base in map(Path, sys.path):
            for sub in ("nvidia/cu13", "nvidia/cuda_nvcc"):
                if (base / sub / "bin" / "nvcc").exists():
                    cuda_home = base / sub
                    env["CUDA_HOME"] = str(cuda_home)
                    break
            if cuda_home:
                break
    bindir = str(Path(sys.executable).parent)
    if (Path(bindir) / "ninja").exists() and bindir not in os.environ.get("PATH", "").split(os.pathsep):
        env["PATH"] = bindir + os.pathsep + os.environ.get("PATH", "")
    folder = _link_folder(cuda_home)
    if folder and str(folder) not in os.environ.get("LIBRARY_PATH", "").split(os.pathsep):
        env["LIBRARY_PATH"] = os.pathsep.join(x for x in (str(folder), os.environ.get("LIBRARY_PATH", "")) if x)
    return env


class Engine:
    def close(self) -> None:
        pass

    def _sample(self, prompts: list[list[int]], n: int, temperature: float, top_p: float, max_tokens: int,
                top_k: int = 0) -> list[list[tuple[list[int], str, str]]]:
        """(completion ids, text, finish reason) for n samples of each prompt."""
        raise NotImplementedError

    def generate(self, prompt_ids: list[list[int]], n: int, temperature: float, top_p: float, max_tokens: int, *,
                 top_k: int = 0, force_ids: list[int] | None = None, answer_tokens: int = 0) -> list[list[Sample]]:
        groups = [[Sample(list(ids), list(c), t, f) for c, t, f in outs]
                  for ids, outs in zip(prompt_ids, self._sample(prompt_ids, n, temperature, top_p, max_tokens, top_k))]
        if force_ids and answer_tokens:
            cut = [s for g in groups for s in g if s.finish_reason in ("length", LOOP_FINISH) and "</think>" not in s.text]
            if cut:
                conts = self._sample([s.prompt_ids + s.completion_ids + list(force_ids) for s in cut], 1, temperature, top_p,
                                     answer_tokens, top_k)
                for s, [(c, t, _)] in zip(cut, conts):
                    s.forced_at, s.n_forced = len(s.completion_ids), len(force_ids)
                    s.completion_ids = s.completion_ids + list(force_ids) + list(c)
                    s.text = s.text + FORCE_TEXT + t
        return groups

    def generate_eval(self, prompt_ids: list[list[int]], *, temperature: float, top_p: float, top_k: int,
                      max_tokens: int, n: int = 1, use_lora: bool = True) -> list[list[Sample]]:
        return [[Sample(list(ids), list(c), t, f) for c, t, f in outs]
                for ids, outs in zip(prompt_ids, self._sample(prompt_ids, n, temperature, top_p, max_tokens, top_k))]


def vllm_dtype() -> str:
    """bf16 where the GPU has it (RTX 30 series and newer), fp16 otherwise (RTX 20 series, T4)."""
    import torch

    return "bfloat16" if torch.cuda.get_device_capability(0) >= (8, 0) else "half"


def _client_is_dead(client) -> bool:
    res = getattr(client, "resources", None)
    return bool(getattr(res, "engine_dead", False) or getattr(client, "engine_dead", False))


class EngineDeadError(RuntimeError):
    """Raised when the vLLM engine core process dies during sampling."""


@contextlib.contextmanager
def _watch_dead_engine(client, poll: float = 0.25):
    """Unblock SyncMPClient.get_output() / call_utility() if EngineCore exits unexpectedly."""
    if client is None:
        yield
        return
    if _client_is_dead(client):
        raise EngineDeadError("vLLM engine core is already dead")
    q = getattr(client, "outputs_queue", None)
    utils = getattr(client, "utility_results", None)
    if q is None and utils is None:
        yield
        return
    done = threading.Event()

    def _watch():
        while not done.wait(poll):
            if _client_is_dead(client):
                err = EngineDeadError("vLLM engine core exited unexpectedly")
                if q is not None:
                    try:
                        q.put_nowait(err)
                    except Exception:  # noqa: BLE001
                        pass
                if isinstance(utils, dict):
                    for fut in list(utils.values()):
                        try:
                            if not fut.done():
                                fut.set_exception(err)
                        except Exception:  # noqa: BLE001
                            pass
                return

    t = threading.Thread(target=_watch, daemon=True, name="vllm-dead-watcher")
    t.start()
    try:
        yield
    finally:
        done.set()
        t.join(timeout=1.0)


class VLLMEngine(Engine):
    frees_trainer_memory = True  # the trainer moves its frozen weights off the GPU while vLLM samples

    def __init__(self, model: str, *, max_model_len: int, gpu_memory_utilization: float, lora_rank: int, seed: int,
                 sleep: bool, enforce_eager: bool = False, kv_cache_dtype: str = "auto", stop_loops: bool = True,
                 quantization: str | None = None):
        dtype = vllm_dtype()
        if dtype == "half":
            os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # as on the Kaggle T4s
        if kv_cache_dtype.startswith("fp8"):
            os.environ.update(cuda_tools_for_jit())
        from vllm import LLM

        self.loop_check = None
        if stop_loops:
            try:
                from vllm.sampling_params import RepetitionDetectionParams

                # A 1- to 64-token pattern repeated 6 times in a row ends the answer. Replayed over the fine-tuned
                # model's 396 benchmark answers this stopped 53, none of them right, and saved 16% of all tokens.
                self.loop_check = RepetitionDetectionParams(max_pattern_size=64, min_count=6)
            except ImportError:
                print("This vLLM cannot stop looping answers; --stop-loops has no effect")

        extra_llm = {"quantization": quantization} if quantization else {}
        repo, revision = split_model(model)
        self.llm = LLM(
            model=repo, revision=revision, tokenizer_revision=revision, dtype=dtype, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
            enable_lora=True, max_lora_rank=lora_rank, max_loras=1, seed=seed, enable_prefix_caching=True,
            enable_sleep_mode=sleep, enforce_eager=enforce_eager, kv_cache_dtype=kv_cache_dtype, **extra_llm,
        )
        self.sleep_enabled, self.asleep, self.lora = sleep, False, None

    def _engine_client(self):
        return getattr(getattr(self.llm, "llm_engine", None), "engine_core", None)

    def set_adapter(self, path, version: int) -> None:
        from vllm.lora.request import LoRARequest

        self.lora = LoRARequest(f"policy-{version}", version, str(path))

    def _call_utility_guarded(self, fn):
        client = self._engine_client()
        try:
            with _watch_dead_engine(client):
                return fn()
        except EngineDeadError:
            raise
        except Exception as exc:
            if _client_is_dead(client) or "shutting down" in str(exc).lower() or type(exc).__name__ == "EngineDeadError":
                raise EngineDeadError(str(exc)) from exc
            raise

    def sleep(self) -> None:
        """Free vLLM's GPU memory (weights to CPU, KV cache dropped) while the trainer runs."""
        if self.sleep_enabled and not self.asleep:
            self._call_utility_guarded(lambda: self.llm.sleep(level=1))
            self.asleep = True

    def wake(self) -> None:
        if self.asleep:
            self._call_utility_guarded(self.llm.wake_up)
            self.asleep = False

    def close(self) -> None:
        if hasattr(self, "llm"):
            client = self._engine_client()
            if client is not None and hasattr(client, "shutdown"):
                try:
                    client.shutdown(timeout=5.0)
                except TypeError:
                    try:
                        client.shutdown()
                    except Exception:  # noqa: BLE001
                        pass
                except Exception:  # noqa: BLE001
                    pass
            del self.llm
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _sample(self, prompts, n, temperature, top_p, max_tokens, top_k=0):
        from vllm import SamplingParams

        self.wake()
        extra = {"repetition_detection": self.loop_check} if self.loop_check else {}
        params = SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=top_k or -1, max_tokens=max_tokens, **extra)
        with _watch_dead_engine(self._engine_client()):
            outs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompts], params, lora_request=self.lora, use_tqdm=False)
        if _client_is_dead(self._engine_client()):
            raise EngineDeadError("vLLM engine core exited during sampling")
        if any(_finish(c) == "abort" for o in outs for c in o.outputs):
            raise EngineDeadError("vLLM aborted in-flight requests (engine shutting down)")
        return [[(list(c.token_ids), c.text, _finish(c)) for c in o.outputs] for o in outs]

    def generate_eval(self, prompt_ids: list[list[int]], *, temperature: float, top_p: float, top_k: int,
                      max_tokens: int, n: int = 1, use_lora: bool = True) -> list[list[Sample]]:
        from vllm import SamplingParams

        self.wake()
        params = SamplingParams(n=n, temperature=temperature, top_p=top_p, top_k=top_k or -1, max_tokens=max_tokens)
        with _watch_dead_engine(self._engine_client()):
            outs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], params,
                                     lora_request=self.lora if use_lora else None, use_tqdm=True)
        if _client_is_dead(self._engine_client()):
            raise EngineDeadError("vLLM engine core exited during evaluation sampling")
        if any(_finish(c) == "abort" for o in outs for c in o.outputs):
            raise EngineDeadError("vLLM aborted in-flight evaluation requests (engine shutting down)")
        return [[Sample(list(ids), list(c.token_ids), c.text, _finish(c)) for c in o.outputs]
                for o, ids in zip(outs, prompt_ids)]


def _finish(c) -> str:
    if c.finish_reason == LOOP_FINISH or getattr(c, "stop_reason", None) == "repetition_detected":
        return LOOP_FINISH
    return c.finish_reason or "stop"


class HFEngine(Engine):
    """Sampling with transformers on the policy itself: batched left-padded for tests, CPU, and native Windows."""

    frees_trainer_memory = False

    def __init__(self, policy, batch_size: int = 8):
        self.policy = policy
        self.batch_size = max(1, int(batch_size))

    def set_adapter(self, path, version: int) -> None:  # the policy is the live model already
        pass

    def sleep(self) -> None:
        pass

    def wake(self) -> None:
        pass

    def _eos_and_pad(self) -> tuple[set[int], int]:
        tok = self.policy.tok
        eos: set[int] = set()
        gen_eos = getattr(getattr(getattr(self.policy, "model", None), "generation_config", None), "eos_token_id", None)
        for src in (tok.eos_token_id, gen_eos):
            if src is not None:
                if isinstance(src, (list, tuple, set)):
                    eos.update(int(t) for t in src if t is not None)
                else:
                    eos.add(int(src))
        vocab = tok.get_vocab()
        if "<|im_end|>" in vocab:
            im_end = tok.convert_tokens_to_ids("<|im_end|>")
            if im_end is not None and im_end != tok.unk_token_id:
                eos.add(int(im_end))
        if not eos:
            raise ValueError("Tokenizer has no eos_token_id")
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else sorted(eos)[0]
        return eos, int(pad_id)

    def _sample(self, prompts, n, temperature, top_p, max_tokens, top_k=0):
        import torch

        model, tok = self.policy.model, self.policy.tok
        eos, pad_id = self._eos_and_pad()
        eos_sorted = sorted(eos)
        flat: list[tuple[int, list[int]]] = [(gi, ids) for gi, ids in enumerate(prompts) for _ in range(n)]
        groups: list[list[tuple[list[int], str, str]]] = [[] for _ in prompts]
        was_training = model.training
        model.eval()
        try:
            for start in range(0, len(flat), self.batch_size):
                chunk = flat[start:start + self.batch_size]
                max_len = max(len(ids) for _, ids in chunk)
                x = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=self.policy.device)
                attn = torch.zeros((len(chunk), max_len), dtype=torch.long, device=self.policy.device)
                for row_i, (_, ids) in enumerate(chunk):
                    x[row_i, max_len - len(ids):] = torch.tensor(ids, dtype=torch.long, device=self.policy.device)
                    attn[row_i, max_len - len(ids):] = 1
                gen_kw = dict(
                    input_ids=x,
                    attention_mask=attn,
                    max_new_tokens=max_tokens,
                    use_cache=True,
                    eos_token_id=eos_sorted,
                    pad_token_id=pad_id,
                )
                if temperature > 0:
                    gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=top_k)
                else:
                    gen_kw.update(do_sample=False)
                with torch.no_grad():
                    out = model.generate(**gen_kw)
                for (gi, _), row in zip(chunk, out[:, max_len:].tolist()):
                    cut = next((i + 1 for i, t in enumerate(row) if t in eos), None)
                    comp = row[:cut] if cut else row
                    text = tok.decode([t for t in comp if t not in eos], skip_special_tokens=False)
                    groups[gi].append((comp, text, "stop" if cut else "length"))
        finally:
            if was_training:
                model.train()
        return groups
