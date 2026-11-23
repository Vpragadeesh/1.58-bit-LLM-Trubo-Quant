#!/usr/bin/env bash
# setup.sh — Portable, idempotent setup for the 1.58-bit-LLM-Trubo-Quant project.
# Works across Arch, Ubuntu/Debian, Fedora/RHEL, openSUSE, and generic Linux via uv.
# Never requires sudo and never touches system Python environments.
set -euo pipefail

# --- Resolve repo root relative to this script, so it works from any directory ---
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

# --- Defaults ---
FORCE_CPU=false
CUDA_TAG=""
PYTHON_VERSION="3.12"
VENV_DIR="$REPO_ROOT/.venv"
SKIP_TESTS=false

usage() {
  cat <<'EOF'
Usage: ./setup.sh [OPTIONS]

Set up the 1.58-bit-LLM-Trubo-Quant environment using uv (distro-agnostic).

Options:
  --cpu                 Force CPU-only PyTorch (and skip CUDA-only packages)
  --cuda <tag>          Override the PyTorch wheel index tag (e.g. cu126, cu128, cu130)
  --python <version>    Python version for the venv (default: 3.12)
  --venv <dir>          Virtualenv directory (default: .venv inside repo root)
  --skip-tests          Skip the pytest smoke test
  -h, --help            Show this help and exit

Notes:
  - uv is auto-installed locally if not found (no sudo, no system packages).
  - The venv is created/reused via `uv venv`; installs run through
    `uv pip install --python <venv>`.
  - CUDA tag is auto-detected from nvidia-smi unless overridden.
EOF
}

# --- Parse arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --cpu) FORCE_CPU=true; shift ;;
    --cuda)
      [[ $# -ge 2 ]] || { echo "error: --cuda requires a tag (e.g. cu128)" >&2; exit 2; }
      CUDA_TAG="$2"; shift 2 ;;
    --python)
      [[ $# -ge 2 ]] || { echo "error: --python requires a version (e.g. 3.12)" >&2; exit 2; }
      PYTHON_VERSION="$2"; shift 2 ;;
    --venv)
      [[ $# -ge 2 ]] || { echo "error: --venv requires a directory" >&2; exit 2; }
      VENV_DIR="$2"; shift 2 ;;
    --skip-tests) SKIP_TESTS=true; shift ;;
    *) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

VENV_PYTHON="$VENV_DIR/bin/python"

# --- Locate or install uv (never sudo, never system pip) ---
UV_PATH=""
if command -v uv >/dev/null 2>&1; then
  UV_PATH="$(command -v uv)"
elif [[ -x "$HOME/.local/bin/uv" ]]; then
  UV_PATH="$HOME/.local/bin/uv"
elif [[ -x "$HOME/.cargo/bin/uv" ]]; then
  UV_PATH="$HOME/.cargo/bin/uv"
fi

if [[ -z "$UV_PATH" ]]; then
  echo "uv not found; installing locally..."
  if command -v curl >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
  elif command -v wget >/dev/null 2>&1; then
    wget -qO- https://astral.sh/uv/install.sh | sh
  else
    echo "error: neither curl nor wget is available to install uv" >&2
    exit 1
  fi
  export PATH="$HOME/.local/bin:$PATH"
  UV_PATH="$(command -v uv 2>/dev/null || true)"
  [[ -n "$UV_PATH" ]] || { echo "error: failed to install uv" >&2; exit 1; }
fi
echo "uv: $("$UV_PATH" --version)"

# --- GPU / CUDA detection (via nvidia-smi, unless --cpu) ---
GPU_NAME=""
CUDA_VER=""
if [[ "$FORCE_CPU" != true ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | tr -d '\r' || true)"
  CUDA_VER="$(nvidia-smi 2>/dev/null | grep -Eo 'CUDA (UMD )?Version:[[:space:]]*[0-9]+\.[0-9]+' | head -n1 | grep -Eo '[0-9]+\.[0-9]+' || true)"
fi

pick_cuda_tag() {
  local ver="$1" major minor
  major="${ver%%.*}"
  minor="${ver#*.}"; minor="${minor%%.*}"
  if (( major >= 13 )); then
    echo "cu128"
  elif (( major == 12 )); then
    if (( minor >= 6 )); then echo "cu126"
    elif (( minor >= 4 )); then echo "cu124"
    else echo "cu124"; fi
  else
    echo "cu124"
  fi
}

TORCH_INDEX_URL=""
if [[ "$FORCE_CPU" == true ]]; then
  CUDA_TAG="cpu"
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
elif [[ -n "$CUDA_TAG" ]]; then
  TORCH_INDEX_URL="https://download.pytorch.org/whl/$CUDA_TAG"
elif [[ -n "$GPU_NAME" ]]; then
  if [[ -n "$CUDA_VER" ]]; then
    CUDA_TAG="$(pick_cuda_tag "$CUDA_VER")"
  else
    CUDA_TAG="cu126"
  fi
  TORCH_INDEX_URL="https://download.pytorch.org/whl/$CUDA_TAG"
else
  CUDA_TAG="cpu"
  TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
fi

if [[ -n "${BNB_CUDA_VERSION:-}" && "$FORCE_CPU" != true ]]; then
  echo "WARNING: BNB_CUDA_VERSION is set in your environment ($BNB_CUDA_VERSION); stale overrides can conflict with the installed PyTorch CUDA runtime."
fi

# --- Create / reuse the virtual environment via uv ---
if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Creating virtualenv at $VENV_DIR (python $PYTHON_VERSION)..."
  "$UV_PATH" venv "$VENV_DIR" --python "$PYTHON_VERSION"
fi
echo "Python: $("$VENV_PYTHON" --version)"

# --- Install torch from the chosen PyTorch index first ---
echo "Installing torch from $TORCH_INDEX_URL ..."
"$UV_PATH" pip install --python "$VENV_PYTHON" torch --index-url "$TORCH_INDEX_URL"

TORCH_VER="$("$VENV_PYTHON" -c 'import torch; print(torch.__version__)')"
printf 'torch==%s\n' "$TORCH_VER" > "$VENV_DIR/torch_constraints.txt"
echo "Pinned torch version: $TORCH_VER"

# --- bitsandbytes on CUDA systems (skip on CPU) ---
if [[ "$FORCE_CPU" != true && "$CUDA_TAG" != "cpu" ]]; then
  echo "Installing bitsandbytes (>=0.45.0) ..."
  "$UV_PATH" pip install --python "$VENV_PYTHON" --constraints "$VENV_DIR/torch_constraints.txt" --extra-index-url "$TORCH_INDEX_URL" --index-strategy unsafe-best-match "bitsandbytes>=0.45.0"
fi

# --- Install project dependencies (editable) + pytest ---
echo "Installing project dependencies (editable) and pytest ..."
"$UV_PATH" pip install --python "$VENV_PYTHON" --constraints "$VENV_DIR/torch_constraints.txt" --extra-index-url "$TORCH_INDEX_URL" --index-strategy unsafe-best-match -e . pytest

# --- Post-install verification ---
echo "Verifying installation ..."
TRITON_DEFAULT_FP_FUSION=1 "$VENV_PYTHON" - <<'PY'
import sys

import torch
import transformers
import ternary_bonsai_turboquant

print(f"python={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu={torch.cuda.get_device_name(0)}")
print(f"transformers={transformers.__version__}")
print("imports OK")
PY

# --- Tests ---
if [[ "$SKIP_TESTS" != true ]]; then
  echo "Running pytest ..."
  "$VENV_PYTHON" -m pytest -q
fi

# --- Activation + ready-to-run instructions ---
echo ""
echo "Setup complete."
case "${SHELL:-}" in
  */fish) ACTIVATE_CMD="source \"$VENV_DIR/bin/activate.fish\"" ;;
  *) ACTIVATE_CMD="source \"$VENV_DIR/bin/activate\"" ;;
esac
echo "Activate the environment:"
echo "  $ACTIVATE_CMD"
echo "Ready to run:"
echo "  python cli.py"
