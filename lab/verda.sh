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
mounts=()
if [[ -n ${QSA_FUSION_CAPTURE:-} ]]; then
    run=${QSA_FUSION_CAPTURE##*/}
    [[ $run =~ ^[0-9]+T[0-9]+Z-qsa-w64$ && -d $QSA_FUSION_CAPTURE/private ]] ||
        { echo "Expected a W64 model capture directory" >&2; exit 2; }
    mounts+=(--mount "type=bind,src=$QSA_FUSION_CAPTURE/private,dst=/captures/$run/private,readonly")
fi
exec docker run --rm --pull=never --network none --gpus device=0 --shm-size 16g \
    -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e TRITON_CACHE_DIR=/root/.cache/triton \
    -v "$cache:/root/.cache" -v "$PWD:/lab" "${mounts[@]}" -w /lab \
    --entrypoint "$1" "$image" "${@:2}"
