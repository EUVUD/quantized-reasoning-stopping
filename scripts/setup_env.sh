#!/usr/bin/env bash
# Build the team's pinned Python environment in .venv and check that it works.
# Usage (from anywhere): bash scripts/setup_env.sh
# Needs: uv (https://docs.astral.sh/uv/) and an NVIDIA driver. vLLM also needs a
# C compiler at run time (Triton compiles small helpers), checked at the end.
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root, so .venv lands next to requirements.txt

PYTHON_VERSION=3.12       # vllm 0.19.0 supports Python 3.10-3.13

command -v uv >/dev/null || {
  echo "uv not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
}

# uv-managed Python ships its own headers (Python.h), which Triton needs; a
# system Python often does not. --clear rebuilds .venv from scratch each run.
uv venv --python "$PYTHON_VERSION" --managed-python --clear .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Confirm the key packages import, print their versions, and check the GPU.
.venv/bin/python - <<'EOF'
from importlib.metadata import version
import shutil, os
import torch, vllm, llmcompressor, compressed_tensors, transformers  # import check

for pkg in ["torch", "vllm", "llmcompressor", "compressed-tensors", "transformers"]:
    print(f"{pkg:20s} {version(pkg)}")
print(f"CUDA available: {torch.cuda.is_available()} (torch built for CUDA {torch.version.cuda})")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# Triton looks for $CC, then clang/gcc; without one, vLLM fails on its first kernel.
if not (os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")):
    print("WARNING: no C compiler found; vLLM will fail. Fix: sudo apt install build-essential")
EOF
echo "Done. Activate with: source .venv/bin/activate"
