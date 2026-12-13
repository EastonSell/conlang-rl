#!/usr/bin/env bash
# One-time setup: a Python 3.12 environment in .venv with the pinned packages, then a GPU check.
set -euo pipefail
cd "$(dirname "$0")"

case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    echo "This is Windows (Git Bash), and vLLM only runs on Linux. Type  wsl  to open Linux, then run setup.sh there." >&2
    exit 1;;
esac

if ! command -v nvidia-smi >/dev/null; then
  echo "nvidia-smi not found. On Linux install the NVIDIA driver (580+); on Windows use WSL2 with the Windows NVIDIA driver." >&2
  exit 1
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

if ! command -v gcc >/dev/null || ! command -v python3-config >/dev/null; then
  echo "Missing a C compiler or Python headers (Triton compiles small kernels at startup). Run this, then setup.sh again:" >&2
  echo "  sudo apt update && sudo apt install -y build-essential python3-dev" >&2
  exit 1
fi

uv venv --clear --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.lock
.venv/bin/python -m conlang_rl.check
echo
echo "Ready. Start training with:  .venv/bin/python -m conlang_rl.train --out runs/grpo"
