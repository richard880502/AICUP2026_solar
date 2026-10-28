#!/usr/bin/env bash
# Changes only detector resize geometry relative to the diverse native arm.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
pv_root="$PWD/outputs/experiments/position_hotspots_20261023/diverse_highres"
pv_parent="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
pv_data="$PWD/data/processed/yolo/position_hotspots_20261023/datasets/diverse"
test -f "$pv_root/smoke/smoke.json"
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
sha256sum "$pv_parent" > "$pv_root/parent.sha256"
sha256sum scripts/pipeline/train_manual_local_hotspots.py \
    scripts/pipeline/train_anythermal_detector.py \
    scripts/pipeline/scale_hotspot_training.py \
    scripts/analysis/evaluate_manual_local_hotspots.py \
    scripts/analysis/evaluate_shared_update_ablation.py \
    scripts/analysis/fit_anythermal_panel_judge.py \
    "$pv_data/manifest.json" > "$pv_root/sources.sha256"
printf 'training_gpu0\n' > "$pv_root/stage.txt"
.venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
    --data "$pv_data" --output "$pv_root/detector" \
    --initial-weights "$pv_parent" --device cuda:0 \
    --epochs 15 --batch 8 --seed 20261022 --learning-rate-scale 0.25 \
    --content-scales 1.0 --min-size 896 --max-size 1280 \
    > "$pv_root/training.log" 2>&1
printf 'fitting_judge_gpu0\n' > "$pv_root/stage.txt"
.venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
    --root "$pv_root" --device cuda:0 \
    > "$pv_root/evaluation.log" 2>&1
printf 'complete\n' > "$pv_root/stage.txt"
