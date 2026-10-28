#!/usr/bin/env bash
# Extracts frozen detector evidence; never trains on calibration views.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_protocol="${1:-$pv_root/fit_feature_protocol.json}"
pv_output="${2:-$pv_root/fit_feature_cache}"
mkdir -p "$pv_output"
for pv_arm in scored_parent multiscale; do
    if [[ "$pv_arm" == scored_parent ]]; then
        pv_weights="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
    else
        pv_weights="$pv_root/multiscale/detector/last.pt"
    fi
    .venv/bin/python -u -m scripts.analysis.evaluate_position_scales \
        --weights "$pv_weights" \
        --protocol "$pv_protocol" --partition fit \
        --output "$pv_output/$pv_arm" --device cuda:0 \
        > "$pv_output/$pv_arm.log" 2>&1
done
