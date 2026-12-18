#!/usr/bin/env bash
# Run on the GPU VM. The container is disposable; the results and JIT cache are not.
set -euo pipefail
cd "$(dirname "$0")"
image=$(python3 -c 'from sources import LOCK; print(LOCK["image"])')
cache="${HOME}/gdn-cache"
mkdir -p results "$cache"
if [[ $# == 0 ]]; then
    set -- bash preflight.sh
fi
exec docker run --rm --pull=never --network none --gpus device=0 --shm-size 16g \
    -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e TRITON_CACHE_DIR=/root/.cache/triton \
    -v "$cache:/root/.cache" -v "$PWD:/lab" -w /lab \
    --entrypoint "$1" "$image" "${@:2}"
