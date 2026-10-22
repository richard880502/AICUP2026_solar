#!/usr/bin/env bash
# Compares fixed oracle context windows on paired gray calibration panels.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_protocol="$pv_root/pixel_balanced/remote_pixel_calibration_protocol.json"
pv_output="$pv_root/context_windows"
for pv_model in manual_local pixel_balanced; do
    if [[ "$pv_model" == manual_local ]]; then
        pv_weights="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
    else
        pv_weights="$pv_root/pixel_balanced/detector/last.pt"
    fi
    .venv/bin/python -u -m scripts.analysis.diagnose_hotspot_context \
        --weights "$pv_weights" \
        --protocol "$pv_protocol" \
        --output "$pv_output/$pv_model" \
        --device cuda:0 \
        > "$pv_output/$pv_model.log" 2>&1
done
