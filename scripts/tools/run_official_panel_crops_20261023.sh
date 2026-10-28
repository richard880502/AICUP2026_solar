#!/usr/bin/env bash
# Extracts complete official crop evidence; only the nine-feature LR is fitted.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_output="$pv_root/panel_crop_official/multiscale"
test -f "$pv_root/panel_crop_official_smoke/smoke.json"
test ! -e "$pv_output"
mkdir -p "$pv_root/panel_crop_official"
sha256sum scripts/analysis/extract_official_panel_crops.py \
    scripts/pipeline/prepare_panel_crop_probe.py \
    scripts/analysis/evaluate_panel_crop_probe.py \
    scripts/analysis/synthetic_panel_stress.py \
    scripts/analysis/fit_anythermal_panel_judge.py \
    "$pv_root/multiscale/detector/last.pt" \
    "$pv_root/multiscale/detector/args.json" \
    "$pv_root/multiscale/evaluation/official_features.json" \
    > "$pv_root/panel_crop_official/sources.sha256"
.venv/bin/python -u -m scripts.analysis.extract_official_panel_crops \
    --weights "$pv_root/multiscale/detector/last.pt" \
    --native "$pv_root/multiscale/evaluation/official_features.json" \
    --output "$pv_output" --device cuda:0 --batch 8 \
    > "$pv_root/panel_crop_official/multiscale.log" 2>&1
