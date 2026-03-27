#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

echo "=== H1 Experiment Setup ==="

# ---- 1. Python 3.12 venv via uv ----
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/4] Creating Python 3.12 virtual environment..."
    uv venv --python 3.12 "$VENV_DIR"
else
    echo "[1/4] Venv already exists, skipping."
fi

echo "[2/4] Installing / upgrading dependencies (uv pip)..."
# Pin Harbor; refresh LiteLLM often so bundled model maps stay current (reduces unmapped-model warnings).
uv pip install --python "$VENV_DIR/bin/python" \
    "harbor==0.1.28" \
    "pandas" \
    "tabulate"
uv pip install --python "$VENV_DIR/bin/python" -U "litellm>=1.60.0"

# ---- 3. Pull vLLM Docker image (needed for model serving) ----
VLLM_IMAGE="vllm/vllm-openai:latest"
echo "[3/4] Pulling vLLM Docker image ($VLLM_IMAGE)..."
docker pull "$VLLM_IMAGE" || echo "WARNING: Could not pull vLLM image. Make sure Docker is running."

echo "[4/4] Done."

echo ""
echo "Setup complete."
echo "  venv:  $VENV_DIR"
echo ""
echo "Recommended: one-shot end-to-end run (setup + vLLM + experiment + container cleanup):"
echo "  bash $SCRIPT_DIR/run.sh"
echo ""
echo "Optional split workflow (e.g. model already running, or re-running conditions):"
echo "  bash serve_model.sh"
echo "  $VENV_DIR/bin/python $SCRIPT_DIR/run_experiment.py"
echo ""
echo "Refresh only LiteLLM later:"
echo "  uv pip install --python $VENV_DIR/bin/python -U litellm"
