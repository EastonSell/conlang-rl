"""Check the local PC hardware and packages before an RL run: CPU, RAM, GPUs, free VRAM, attention, and vLLM."""
from __future__ import annotations

import importlib.util
import os
import sys


def _system_ram_gib() -> float | None:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 * 1024), 1)
        elif sys.platform == "win32":
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / 2**30, 1)
    except OSError:
        return None
    return None


def main() -> None:
    import peft
    import torch
    import transformers

    ram_gib = _system_ram_gib()
    ram_str = f"{ram_gib:.1f} GiB RAM" if ram_gib is not None else "RAM unknown"
    bnb = importlib.util.find_spec("bitsandbytes") is not None
    print(f"Python {sys.version.split()[0]}, CPU {os.cpu_count() or '?'} threads, {ram_str}")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, transformers {transformers.__version__}, peft {peft.__version__}, bitsandbytes {'yes' if bnb else 'no'}")

    if not torch.cuda.is_available():
        sys.exit("No GPU visible to PyTorch. Check `nvidia-smi`; this build needs NVIDIA driver 580 or newer.")

    n_gpus = torch.cuda.device_count()
    gpu_info = []
    for i in range(n_gpus):
        p = torch.cuda.get_device_properties(i)
        cap = torch.cuda.get_device_capability(i)
        free_b, total_b = torch.cuda.mem_get_info(i)
        free_gib, total_gib = free_b / 2**30, total_b / 2**30
        bf16 = cap >= (8, 0)
        fp8_kv = cap >= (8, 9)
        if free_gib > 1.0:
            x = torch.randn(1024, 1024, device=f"cuda:{i}", dtype=torch.bfloat16 if bf16 else torch.float16)
            ok = torch.isfinite(x @ x).all().item()
            del x
            torch.cuda.empty_cache()
            status = "matmul ok" if ok else "matmul FAILED"
        else:
            status = "busy (<1 GiB free, skipped matmul)"
        role = "training + sampling (bf16)" if bf16 else "scoring (fp16)"
        fp8_str = "fp8-kv ok" if fp8_kv else "no fp8-kv"
        print(f"GPU {i}: {p.name}, {free_gib:.1f}/{total_gib:.1f} GiB free, compute {cap[0]}.{cap[1]}, {fp8_str}, {status} -> {role}")
        gpu_info.append((i, p.name, total_gib, free_gib, cap))

    try:
        import vllm

        print(f"vLLM {vllm.__version__}")
    except Exception as e:  # noqa: BLE001
        if sys.platform == "win32":
            print(f"vLLM unavailable on Windows ({e}); use --engine hf or run inside WSL2 Ubuntu.")
        else:
            sys.exit(f"vLLM failed to import: {e}")

    print("\nRecommended local setup:")
    best = max(gpu_info, key=lambda g: g[2])
    if n_gpus == 1:
        print(f"  Single GPU ({best[1]}, {best[2]:.0f} GiB): trainer offloads frozen weights while vLLM samples.")
        print("  Train + periodic eval:  .venv/bin/python -m conlang_rl.train --out runs/grpo --eval-every 20")
        print("  Score all saved ckpts:  .venv/bin/python -m conlang_rl.evaluate --watch runs/grpo --once --gpu largest")
    else:
        print("  Multi-GPU detected: train on largest GPU, watch/score on smallest GPU.")
        print("  Train:  .venv/bin/python -m conlang_rl.train --out runs/grpo")
        print("  Watch:  .venv/bin/python -m conlang_rl.evaluate --watch runs/grpo --gpu smallest")


if __name__ == "__main__":
    main()
