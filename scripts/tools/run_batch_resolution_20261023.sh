#!/usr/bin/env bash
# Separates batch-synchronized resize from torchvision's per-image sampling.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023/resolution_training/batch_mixed"
pv_parent="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
pv_data="$PWD/data/processed/yolo/position_hotspots_20261023/datasets/diverse"
mkdir -p "$pv_root"
test ! -e "$pv_root/detector"
trap 'printf "failed\n" > "$pv_root/stage.txt"' ERR
while true; do
    pv_free=$(nvidia-smi -i 0 --query-gpu=memory.free \
        --format=csv,noheader,nounits)
    if (( pv_free >= 3500 )); then
        break
    fi
    printf 'waiting_gpu0\n' > "$pv_root/stage.txt"
    sleep 30
done
pv_common=(
    --data "$pv_data" --initial-weights "$pv_parent" --device cuda:0
    --batch 8 --seed 20261022 --learning-rate-scale 0.25
    --content-scales 1.0 --min-size 448 --max-size 1280
    --train-min-sizes 448 672 896 --batch-resolution
)
sha256sum "$pv_parent" "$pv_data/manifest.json" \
    pvdefect/models/batch_resolution.py \
    scripts/pipeline/train_anythermal_detector.py \
    scripts/pipeline/train_manual_local_hotspots.py > "$pv_root/sources.sha256"
printf 'smoke_gpu0\n' > "$pv_root/stage.txt"
.venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
    "${pv_common[@]}" --epochs 1 --smoke-steps 3 --output "$pv_root/smoke" \
    > "$pv_root/smoke.log" 2>&1
printf 'training_gpu0\n' > "$pv_root/stage.txt"
.venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
    "${pv_common[@]}" --epochs 15 --output "$pv_root/detector" \
    > "$pv_root/training.log" 2>&1
printf 'evaluating_gpu0\n' > "$pv_root/stage.txt"
.venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
    --root "$pv_root" --device cuda:0 > "$pv_root/evaluation.log" 2>&1
.venv/bin/python -u -m scripts.analysis.evaluate_panel_views \
    --root "$pv_root" --device cuda:0 > "$pv_root/held_views.log" 2>&1
printf 'complete\n' > "$pv_root/stage.txt"
