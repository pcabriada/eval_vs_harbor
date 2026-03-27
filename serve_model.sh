#!/usr/bin/env bash
#
# Start vLLM in Docker for H1 experiments.
#
# Logs:
#   - Streamed to $LOG_DIR/vllm-<container>-<timestamp>.log
#   - Symlink $LOG_DIR/vllm-latest.log → that file
#   - Background stream keeps running after this script exits successfully (disowned)
#   - On failure, last LOG_TAIL_ON_ERROR lines are printed from docker logs
#
# Examples:
#   bash serve_model.sh
#   MODEL_NAME=Qwen/Qwen3.5-35B-A3B GPU_MEMORY_UTILIZATION=0.92 bash serve_model.sh
#   VLLM_EXTRA_ARGS="--max-model-len 4096" bash serve_model.sh
#   STREAM_LOGS_TO_FILE=0 bash serve_model.sh   # only docker logs, no file
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-0.6B}"
CONTAINER_NAME="${CONTAINER_NAME:-h1-vllm-qwen3}"
PORT="${PORT:-8099}"
# Keep in sync with run_experiment.py --max-model-len (LiteLLM registration uses the same value).
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.5}"
# Extra CLI args for vLLM (quoted string), e.g. '--quantization awq' or '--max-model-len 4096'
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"

# Logging
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
STREAM_LOGS_TO_FILE="${STREAM_LOGS_TO_FILE:-1}"
LOG_TAIL_ON_ERROR="${LOG_TAIL_ON_ERROR:-120}"
mkdir -p "$LOG_DIR"
LOG_TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${LOG_FILE:-$LOG_DIR/vllm-${CONTAINER_NAME}-${LOG_TS}.log}"
LATEST_LINK="$LOG_DIR/vllm-latest.log"

docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

echo "Starting vLLM server for $MODEL_NAME on port $PORT (max-model-len=$MAX_MODEL_LEN, gpu-mem-util=$GPU_MEMORY_UTILIZATION) ..."
echo "Logs directory: $LOG_DIR"
if [[ "$STREAM_LOGS_TO_FILE" == "1" ]]; then
  : >"$LOG_FILE"
  ln -sfn "$LOG_FILE" "$LATEST_LINK"
  echo "Log file:       $LOG_FILE"
  echo "Also:           tail -f $LATEST_LINK"
fi
echo "Tip: OOM / engine errors → lower MAX_MODEL_LEN, raise GPU_MEMORY_UTILIZATION, use a smaller model, or set VLLM_EXTRA_ARGS (e.g. quantization). Check: nvidia-smi"

# shellcheck disable=SC2206
_extra=()
if [[ -n "$VLLM_EXTRA_ARGS" ]]; then
  read -r -a _extra <<<"$VLLM_EXTRA_ARGS"
fi

docker run -d \
  --name "$CONTAINER_NAME" \
  --gpus all \
  -p "${PORT}:8000" \
  --ipc=host \
  -e "HF_TOKEN=${HF_TOKEN:-}" \
  -e "PYTORCH_ALLOC_CONF=${PYTORCH_ALLOC_CONF:-expandable_segments:True}" \
  vllm/vllm-openai:latest \
  --model "$MODEL_NAME" \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --dtype auto \
  --trust-remote-code \
  "${_extra[@]}"

echo "Container '$CONTAINER_NAME' started."

if [[ "$STREAM_LOGS_TO_FILE" == "1" ]]; then
  # Append all container output to file; survives after script exits (disowned).
  docker logs -f "$CONTAINER_NAME" >>"$LOG_FILE" 2>&1 &
  _logf_pid=$!
  disown "$_logf_pid" 2>/dev/null || true
fi

echo "Waiting for vLLM health endpoint..."

_fail_report() {
  echo ""
  echo "ERROR: vLLM did not become healthy in time (container may have exited with OOM or load error)."
  echo "--- docker logs (last $LOG_TAIL_ON_ERROR lines) ---"
  docker logs --tail "$LOG_TAIL_ON_ERROR" "$CONTAINER_NAME" 2>&1 || true
  if [[ "$STREAM_LOGS_TO_FILE" == "1" ]] && [[ -f "$LOG_FILE" ]]; then
    echo "--- log file (last $LOG_TAIL_ON_ERROR lines): $LOG_FILE ---"
    tail -n "$LOG_TAIL_ON_ERROR" "$LOG_FILE" 2>/dev/null || true
  fi
  echo ""
  echo "Full logs:    docker logs $CONTAINER_NAME"
  echo "Follow:       docker logs -f $CONTAINER_NAME"
  [[ "$STREAM_LOGS_TO_FILE" == "1" ]] && echo "Log file:     $LOG_FILE"
}

for _ in $(seq 1 120); do
  if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "vLLM is ready at http://localhost:${PORT}/v1"
    echo "OpenAI base:  http://localhost:${PORT}/v1"
    exit 0
  fi
  # Fail fast if the container already exited (e.g. OOM during engine init)
  _st="$(docker inspect -f '{{.State.Status}}' "$CONTAINER_NAME" 2>/dev/null || echo missing)"
  if [[ "$_st" == "exited" ]] || [[ "$_st" == "dead" ]] || [[ "$_st" == "missing" ]]; then
    _fail_report
    exit 1
  fi
  sleep 2
done

_fail_report
exit 1
