#!/usr/bin/env bash
# Evaluates the saved18-feature fusion without refitting thresholds or weights.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
.venv/bin/python -u -m scripts.analysis.evaluate_field_crop_views \
    --field-root "$pv_root/multiscale" \
    --field-views "$pv_root/held_view_comparison/multiscale/features.json" \
    --crops "$pv_root/panel_crop_official/multiscale" \
    --fusion "$pv_root/panel_crop_official/fusion" \
    --output "$pv_root/panel_crop_official/held_views" \
    --device cuda:0 --batch 8 \
    > "$pv_root/panel_crop_official/held_views.log" 2>&1
