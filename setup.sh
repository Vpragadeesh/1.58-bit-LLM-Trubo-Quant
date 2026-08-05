#!/usr/bin/env bash
set -euo pipefail

# setup.sh — TurboQuant project setup
# Usage: ./setup.sh [--model MODEL_NAME] [--device cpu|cuda] [--dev]

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
DEVICE="${DEVICE:-auto}"
DEV_MODE=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL_NAME="$2"; shift 2 ;;
        --device) DEVICE="$2"; shift 2 ;;
        --dev) DEV_MODE=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "=== TurboQuant Setup ==="
echo "Model: $MODEL_NAME"
echo "Device: $DEVICE"
echo "Dev mode: $DEV_MODE"
echo ""

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found"
    exit 1
fi
echo "Python: $(python3 --version)"

# Check uv
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
echo "uv: $(uv --version)"

# Sync dependencies
echo ""
echo "=== Installing dependencies ==="
if [[ "$DEV_MODE" == true ]]; then
    uv sync --all-extras
else
    uv sync
fi

# Install package in editable mode
echo ""
echo "=== Installing package ==="
uv pip install -e .

# Pre-download model (optional)
echo ""
echo "=== Pre-downloading model: $MODEL_NAME ==="
python3 -c "
from transformers import AutoConfig, AutoTokenizer
print('Downloading config...')
AutoConfig.from_pretrained('$MODEL_NAME', trust_remote_code=True)
print('Downloading tokenizer...')
AutoTokenizer.from_pretrained('$MODEL_NAME', trust_remote_code=True)
print('Model artifacts cached.')
" 2>&1 | grep -v "^$" || true

# Verify install
echo ""
echo "=== Verifying installation ==="
PYTHONPATH=src:. python -c "
from ternary_bonsai_turboquant import TurboQuantRuntime, TurboQuantRuntimeConfig
print('Imports OK')

from ternary_bonsai_turboquant.runtime import StagedTimingProfiler, MemoryMonitor, measure_memory_breakdown
print('Runtime modules OK')

from ternary_bonsai_turboquant.benchmarks import validate_paper_claims, run_synthetic_niah
print('Benchmarks OK')

print('All modules verified.')
"

# Quick test
echo ""
echo "=== Quick smoke test ==="
PYTHONPATH=src:. python -c "
from ternary_bonsai_turboquant.cli import main
import sys
sys.argv = ['tbq', 'benchmark', '--model', '$MODEL_NAME', '--prompt', 'test', '--max-new-tokens', '1']
main()
" 2>&1 | tail -3

echo ""
echo "=== Setup complete ==="
echo ""
echo "Run benchmark:"
echo "  PYTHONPATH=src:. python -m ternary_bonsai_turboquant.cli benchmark --model $MODEL_NAME --prompt \"Hello\" --max-new-tokens 4"
echo ""
echo "Run interactive chat:"
echo "  PYTHONPATH=src:. python run.py --model $MODEL_NAME --max-new-tokens 128"
echo ""
echo "Run tests:"
echo "  python -m pytest -q"