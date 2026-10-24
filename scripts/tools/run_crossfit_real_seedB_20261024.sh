#!/usr/bin/env bash
# Cross-fitting (second seed set): one pixel_balanced-recipe detector per scene-group fold, each blind to its held fold (GPU0).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
pv_root="$PWD/outputs/experiments/crossfit_real_seedB_20261024"
pv_parent="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
pv_data="$PWD/data/processed/yolo/crossfit_real_20261023"
mkdir -p "$pv_root"
exec 9>"$pv_root/run.lock"
flock -n 9 || exit 1
for pv_fold in 0 1 2 3 4; do
    pv_arm="$pv_root/fold$pv_fold"
    if [[ -f "$pv_arm/evaluation/complete.json" ]]; then continue; fi
    mkdir -p "$pv_arm"
    printf 'fold%s training\n' "$pv_fold" > "$pv_root/stage.txt"
    .venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
        --data "$pv_data/fold$pv_fold" --output "$pv_arm/detector" \
        --initial-weights "$pv_parent" --device cuda:0 \
        --epochs 15 --batch 8 --seed "2026104$pv_fold" --learning-rate-scale 0.25 \
        --content-scales 1.0 0.75 0.5 --min-size 448 --max-size 640 \
        > "$pv_arm/training.log" 2>&1
    printf 'fold%s evaluating\n' "$pv_fold" > "$pv_root/stage.txt"
    .venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
        --root "$pv_arm" --device cuda:0 > "$pv_arm/evaluation.log" 2>&1
done
printf 'complete\n' > "$pv_root/stage.txt"
