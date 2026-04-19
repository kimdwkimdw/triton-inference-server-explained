#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${TRITON_CONTAINER_NAME:-triton-torch-example}"
docker rm -f "${CONTAINER_NAME}"
