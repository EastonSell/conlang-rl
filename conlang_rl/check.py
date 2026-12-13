"""Check the GPUs before a run: what PyTorch sees, and a small computation on each."""
import sys


def main() -> None:
    import torch

    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        sys.exit("No GPU visible to PyTorch. Check `nvidia-smi`; this build needs NVIDIA driver 580 or newer.")
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        cap = torch.cuda.get_device_capability(i)
        x = torch.randn(1024, 1024, device=f"cuda:{i}", dtype=torch.float16)
        ok = torch.isfinite(x @ x).all().item()
        role = "training + sampling (bf16)" if cap >= (8, 0) else "scoring (fp16)"
        print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GiB, compute {cap[0]}.{cap[1]}, matmul {'ok' if ok else 'FAILED'} -> {role}")
    try:
        import vllm

        print(f"vLLM {vllm.__version__}")
    except Exception as e:  # noqa: BLE001
        sys.exit(f"vLLM failed to import: {e}")


if __name__ == "__main__":
    main()
