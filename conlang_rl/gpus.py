"""Pick which GPU a process uses, before torch or vLLM start."""
from __future__ import annotations

import os
import subprocess


def list_gpus() -> list[tuple[int, str, int]]:
    """(nvidia-smi index, name, memory in MiB) for every GPU, or [] without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        index, name, mem = (x.strip() for x in line.split(","))
        gpus.append((int(index), name, int(float(mem))))
    return gpus


def select(which: str) -> None:
    """Make one GPU visible: 'largest' or 'smallest' by memory, or an nvidia-smi index. An existing
    CUDA_VISIBLE_DEVICES wins, so you can always choose by hand."""
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        print(f"Using CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} as set")
        return
    gpus = list_gpus()
    if not gpus:
        return
    if which.isdigit():
        pick = next((g for g in gpus if g[0] == int(which)), None)
        if pick is None:
            raise SystemExit(f"no GPU with index {which}; nvidia-smi lists {[g[0] for g in gpus]}")
    elif which == "largest":
        pick = max(gpus, key=lambda g: (g[2], -g[0]))
    elif which == "smallest":
        pick = min(gpus, key=lambda g: (g[2], g[0]))
    else:
        raise SystemExit(f"--gpu must be largest, smallest or an index, not {which!r}")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # the order nvidia-smi numbers GPUs in
    os.environ["CUDA_VISIBLE_DEVICES"] = str(pick[0])
    print(f"Using GPU {pick[0]}: {pick[1]} ({pick[2] / 1024:.0f} GB)")
