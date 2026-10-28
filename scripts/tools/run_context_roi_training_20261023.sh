#!/usr/bin/env bash
# Fits a context-pooled detector and evaluates its frozen official-panel head.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_data="$PWD/data/processed/yolo/pixel_balanced_hotspots_20261023"
pv_output="$pv_root/context_roi14"
pv_weights="$pv_root/pixel_balanced/detector/last.pt"
test -f "$pv_data/datasets/diverse/manifest.json"
test -f "$pv_weights"
mkdir -p "$pv_output"
.venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
    --data "$pv_data/datasets/diverse" \
    --output "$pv_output/smoke" \
    --initial-weights "$pv_weights" \
    --device cuda:0 --epochs 1 --batch 8 --smoke-steps 2 \
    --content-scales 1.0 0.75 0.5 --roi-context-pixels 14 \
    > "$pv_output/smoke.log" 2>&1
.venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
    --data "$pv_data/datasets/diverse" \
    --output "$pv_output/detector" \
    --initial-weights "$pv_weights" \
    --device cuda:0 --epochs 15 --batch 8 \
    --content-scales 1.0 0.75 0.5 --roi-context-pixels 14 \
    > "$pv_output/training.log" 2>&1
.venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
    --root "$pv_output" --device cuda:0 \
    > "$pv_output/evaluation.log" 2>&1
