#!/usr/bin/env bash
set -euo pipefail

CONFIG="${CONFIG:-config.yaml}"
LOG_LEVEL="${LOG_LEVEL:-info}"

if [[ ! -f "${CONFIG}" ]]; then
  echo "${CONFIG} not found. Creating it from config.example.yaml"
  cp config.example.yaml "${CONFIG}"
fi

python forwarder.py --config "${CONFIG}" --log-level "${LOG_LEVEL}"
