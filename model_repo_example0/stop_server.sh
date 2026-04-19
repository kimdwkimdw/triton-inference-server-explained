#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${TRITON_CONTAINER_NAME:-triton-model-repo-example0}"
docker rm -f "${CONTAINER_NAME}"
