#!/usr/bin/env bash
set -euo pipefail

export MODEL="${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen2.5-1.5b}"
export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.42}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
export API_KEY="${API_KEY:-EMPTY}"

mkdir -p logs

echo "Starting vLLM replica on port ${PORT} with model ${MODEL}"
vllm serve "${MODEL}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --api-key "${API_KEY}" \
  --dtype auto \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --enable-prefix-caching \
  2>&1 | tee "logs/vllm-${PORT}.log"
