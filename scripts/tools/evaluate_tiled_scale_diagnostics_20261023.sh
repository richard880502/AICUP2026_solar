#!/usr/bin/env bash
# Compares frozen scored and multiscale detectors using the same tiled views.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_protocol="$PWD/data/processed/yolo/position_hotspots_calibration_20261023/protocol.json"
mkdir -p "$pv_root/tiled_scale_comparison"
for pv_arm in baseline multiscale; do
    if [[ "$pv_arm" == baseline ]]; then
        pv_weights="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
    else
        pv_weights="$pv_root/multiscale/detector/last.pt"
    fi
    while true; do
        pv_free=$(nvidia-smi -i 0 --query-gpu=memory.free \
            --format=csv,noheader,nounits)
        if (( pv_free >= 3500 )); then
            break
        fi
        sleep 30
    done
    .venv/bin/python -u -m scripts.analysis.evaluate_position_scales \
        --weights "$pv_weights" --protocol "$pv_protocol" \
        --device cuda:0 --tiles \
        --output "$pv_root/tiled_scale_comparison/$pv_arm" \
        > "$pv_root/tiled_scale_comparison/$pv_arm.log" 2>&1
done
printf 'complete\n' > "$pv_root/tiled_scale_comparison/stage.txt"
