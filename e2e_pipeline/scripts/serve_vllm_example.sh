#!/usr/bin/env bash
set -euo pipefail

: "${BASE_MODEL:?Set BASE_MODEL to the base OLMo model path}"
: "${ADAPTER_DIR:?Set ADAPTER_DIR to your final_adapter or best_adapter directory}"

SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-olmo3-domain}"
API_KEY="${API_KEY:-dummy}"
GUIDED_BACKEND="${GUIDED_BACKEND:-xgrammar}"

vllm serve "${BASE_MODEL}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --api-key "${API_KEY}" \
  --enable-lora \
  --lora-modules "${SERVED_MODEL_NAME}=${ADAPTER_DIR}" \
  --structured-outputs-config.backend "${GUIDED_BACKEND}"
