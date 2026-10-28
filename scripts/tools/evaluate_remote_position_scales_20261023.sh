#!/usr/bin/env bash
# Benchmarks fixed epoch15 checkpoints on one held-scene scale protocol.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_protocol="$PWD/data/processed/yolo/position_hotspots_calibration_20261023/protocol.json"
trap 'printf "failed\n" > "$pv_root/remote_scale_stage.txt"' ERR
printf 'waiting_primary_evaluation\n' > "$pv_root/remote_scale_stage.txt"
while [[ $(cat "$pv_root/remote_stage.txt") != model_evaluation_complete ]]; do
    if ! systemctl --user is-active --quiet pv-position-hotspots-20261023.service; then
        test "$(cat "$pv_root/remote_stage.txt")" = model_evaluation_complete
    fi
    sleep 30
done
sha256sum --quiet -c "$pv_root/remote_calibration.sha256"
for pv_arm in baseline control diverse multiscale; do
    if [[ "$pv_arm" == baseline ]]; then
        pv_weights="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
    else
        pv_weights="$pv_root/$pv_arm/detector/last.pt"
        test -f "$pv_root/$pv_arm/detector/complete.json"
    fi
    printf 'evaluating_%s\n' "$pv_arm" > "$pv_root/remote_scale_stage.txt"
    while true; do
        pv_free=$(nvidia-smi -i 0 --query-gpu=memory.free \
            --format=csv,noheader,nounits)
        if (( pv_free >= 3500 )); then
            break
        fi
        sleep 30
    done
    mkdir -p "$pv_root/scale_comparison"
    .venv/bin/python -u -m scripts.analysis.evaluate_position_scales \
        --weights "$pv_weights" --protocol "$pv_protocol" \
        --device cuda:0 --output "$pv_root/scale_comparison/$pv_arm" \
        > "$pv_root/scale_comparison/$pv_arm.log" 2>&1
done
printf 'complete\n' > "$pv_root/remote_scale_stage.txt"
