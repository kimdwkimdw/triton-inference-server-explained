#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL_REPO="${SCRIPT_DIR}/model_repository"
IMAGE="${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:26.03-pyt-python-py3}"
CONTAINER_NAME="${TRITON_CONTAINER_NAME:-triton-model-repo-example0}"

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run -d \
  --name "${CONTAINER_NAME}" \
  -p 8000:8000 \
  -p 8001:8001 \
  -p 8002:8002 \
  -v "${MODEL_REPO}:/models" \
  "${IMAGE}" \
  tritonserver \
  --model-repository=/models \
  --log-verbose=1

echo "started ${CONTAINER_NAME}"
echo "logs: docker logs -f ${CONTAINER_NAME}"
