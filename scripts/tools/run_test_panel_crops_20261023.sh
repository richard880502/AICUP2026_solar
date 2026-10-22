#!/usr/bin/env bash
# Extracts all test panels from existing geometry; no prediction-count tuning.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
.venv/bin/python -u -m scripts.analysis.extract_test_panel_crops \
    --weights "$pv_root/multiscale/detector/last.pt" \
    --audit "$pv_root/multiscale/evaluation/candidate_audit.json" \
    --geometry outputs/experiments/india_full_20261020/original_geometry_best_known_text.json \
    --output "$pv_root/panel_crop_official/test_features" \
    --device cuda:0 --batch 8 \
    > "$pv_root/panel_crop_official/test_features.log" 2>&1
