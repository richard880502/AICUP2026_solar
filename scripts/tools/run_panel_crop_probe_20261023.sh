#!/usr/bin/env bash
# Compares frozen detector heads on the same prepared panel calibration set.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_output="$pv_root/panel_crop_probe"
for pv_arm in multiscale pixel_balanced; do
    .venv/bin/python -u -m scripts.analysis.evaluate_panel_crop_probe \
        --weights "$pv_root/$pv_arm/detector/last.pt" \
        --protocol "$pv_output/remote_protocol.json" \
        --output "$pv_output/$pv_arm" --device cuda:0 \
        > "$pv_output/$pv_arm.log" 2>&1
done
