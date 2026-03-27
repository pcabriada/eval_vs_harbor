#!/usr/bin/env bash
#
# One-shot runner: setup → serve model → run experiment → stop model.
# Usage:
#   bash run.sh                    # defaults: 5 tasks; terminal-bench-aligned (100 turns, τ×96, etc.)
#   bash run.sh --n-tasks 10       # override anything that run_experiment.py accepts
#
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="$SCRIPT_DIR/.venv/bin/python"

# ---------- 1. Setup (idempotent) ----------
echo ">>> Step 1: Setup"
bash "$SCRIPT_DIR/setup.sh"

# ---------- 2. Serve model ----------
echo ""
echo ">>> Step 2: Serve Qwen3-0.6B"
bash "$SCRIPT_DIR/serve_model.sh"

# ---------- 3. Run experiment ----------
echo ""
echo ">>> Step 3: Run H1 experiment"
"$VENV_PYTHON" "$SCRIPT_DIR/run_experiment.py" "$@"

# ---------- 4. Cleanup ----------
echo ""
echo ">>> Step 4: Stopping model container"
docker rm -f h1-vllm-qwen3 2>/dev/null || true
echo "Done. Results are under $SCRIPT_DIR/h1_results/<run_id>/ (see printed Run directory, or config.json run_directory)"
