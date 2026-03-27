#!/usr/bin/env bash
# H2: outcome/compare run (requires --model). Optional: forward args to run_experiment_h2.py
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"

echo ">>> Setup"
bash "$SCRIPT_DIR/setup.sh"

echo ""
echo "Tip: start vLLM with the same HF id as LiteLLM expects, e.g.:"
echo "  MODEL_NAME=Qwen/Qwen3-8B MAX_MODEL_LEN=8192 bash serve_model.sh"
echo "  bash run_h2.sh --model openai/Qwen/Qwen3-8B --n-tasks 10 --max-turns 80"
echo ""

echo ""
echo ">>> Serve model (ensure MODEL_NAME / MAX_MODEL_LEN match your vLLM launch)"
bash "$SCRIPT_DIR/serve_model.sh"

echo ""
echo ">>> H2 experiment"
"$VENV_PYTHON" "$SCRIPT_DIR/run_experiment_h2.py" "$@"

echo ""
echo ">>> Stop vLLM container"
docker rm -f h1-vllm-qwen3 2>/dev/null || true
echo "Done. See $SCRIPT_DIR/h2_results/h2_results.json"
