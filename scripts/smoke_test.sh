#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:9000}"
MODEL="${SERVED_MODEL_NAME:-qwen2.5-1.5b}"

echo "[1/3] healthz"
curl -fsS "${BASE_URL}/healthz"
echo

echo "[2/3] debug route"
curl -fsS -X POST "${BASE_URL}/router/debug_route" \
  -H "Content-Type: application/json" \
  --data-binary @- <<JSON | python -m json.tool
{
  "model": "${MODEL}",
  "routing": {
    "route_strategy": "prefix_hash",
    "prefix_key": "smoke_test_shared_prefix"
  },
  "messages": [
    {"role": "system", "content": "你是一个严谨的技术助手。"},
    {"role": "user", "content": "请用一句话解释 KV Cache。"}
  ],
  "max_tokens": 64,
  "temperature": 0
}
JSON

echo "[3/3] chat completions"
curl -fsS -X POST "${BASE_URL}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @- <<JSON | python -m json.tool
{
  "model": "${MODEL}",
  "routing": {
    "route_strategy": "prefix_hash",
    "prefix_key": "smoke_test_shared_prefix"
  },
  "messages": [
    {"role": "system", "content": "你是一个严谨的技术助手。"},
    {"role": "user", "content": "请用一句话解释 Prefix Caching。"}
  ],
  "max_tokens": 64,
  "temperature": 0
}
JSON
