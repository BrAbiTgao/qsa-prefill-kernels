#!/usr/bin/env bash
# On the GPU host only. No downloads, SSH, instance or disk lifecycle actions.
set -euo pipefail
cd "$(dirname "$0")"
phase=hier
capture=20261213T085527763041Z-qsa-union
if [[ ${1:-} =~ ^(adaptive|reload|v2|operator|w64)$ ]]; then
    phase=$1
    capture=20261215T154514117640Z-qsa-hier
    shift
fi
case "${1:-}" in
    fusion)
        [[ $phase == hier && $# == 2 && -f $2/COMPLETE ]] ||
            { echo "Use: bash hier.sh fusion /absolute/path/to/completed-qsa-w64" >&2; exit 2; }
        export QSA_FUSION_CAPTURE
        QSA_FUSION_CAPTURE=$(realpath "$2")
        bash verda.sh python3 qsa_regroup_probe.py --fusion --repeats 36 \
            --layers "/captures/${QSA_FUSION_CAPTURE##*/}/private"
        ;;
    smoke)
        bash verda.sh
        bash verda.sh python3 qsa_union_probe.py --run "--$phase" --length 16384
        ;;
    model|e2e)
        if [[ $1 == e2e && $phase != v2 ]]; then
            echo "Use: bash hier.sh v2 e2e" >&2
            exit 2
        fi
        model=$(python3 -c 'from sources import LOCK
m = LOCK["model"]
print("/root/.cache/huggingface/hub/models--" + m["id"].replace("/", "--") + "/snapshots/" + m["revision"])')
        bash verda.sh python3 sources.py check-model "$model"
        if [[ $1 == e2e ]]; then
            bash verda.sh python3 qsa_lab.py --run --phase e2e-v2 --rounds 8 --model "$model"
        elif [[ $phase == w64 ]]; then
            bash verda.sh python3 qsa_lab.py --run --phase w64 --capture-union --rounds 12 --model "$model"
        else
            bash verda.sh python3 qsa_lab.py --run --phase "$phase" --capture-union --model "$model"
        fi
        ;;
    replay|ncu|sweep)
        if [[ $phase != hier && $1 == sweep ]]; then
            echo "The $phase comparison uses fixed schedules, not --sweep." >&2
            exit 2
        fi
        run=${2:-$capture}
        # Retired experiment captures still contain valid raw replay inputs.
        [[ $run =~ ^[0-9]+T[0-9]+Z-qsa-(union|hier|adaptive|lazy|reload|v2|operator|w64)$ && -f results/$run/COMPLETE ]] ||
            { echo "Need a completed model capture run ID for $phase." >&2; exit 2; }
        opts=()
        cases=(2 3)
        if [[ $1 == ncu ]]; then
            opts=(--profile-rows 4 --ncu)
            if [[ $phase != w64 ]]; then cases=(3); fi
        elif [[ $1 == sweep ]]; then
            opts=(--sweep)
        fi
        layers=(39)
        if [[ $phase == w64 ]]; then
            opts+=(--all-layers)
            layers=({3..39..4})
        fi
        for id in "${cases[@]}"; do
            for layer in "${layers[@]}"; do
                file="results/$run/private/case$id-layer$layer.safetensors"
                [[ -s $file ]] || { echo "Missing $file. Run the $phase model stage to recapture." >&2; exit 2; }
            done
        done
        for id in "${cases[@]}"; do
            bash verda.sh python3 qsa_union_probe.py --run "--$phase" "${opts[@]}" \
                --replay "/lab/results/$run/private/case$id-layer39.safetensors"
        done
        ;;
    *) echo "Usage: bash hier.sh [adaptive|reload|v2|operator|w64] smoke|model|replay [run-id]|ncu [run-id] (hier only: sweep [run-id]; v2 only: e2e); fusion W64_RUN_DIR" >&2; exit 2 ;;
esac
