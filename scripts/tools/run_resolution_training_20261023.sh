#!/usr/bin/env bash
# Matches examples/updates while comparing fixed and mixed network resolution.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023/resolution_training"
pv_data="$PWD/data/processed/yolo/position_hotspots_20261023/datasets/diverse"
pv_parent="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
mkdir -p "$pv_root"
trap 'printf "failed\n" > "$pv_root/stage.txt"' ERR

pv_train() {
    local pv_arm="$1"
    local pv_sizes=(448)
    if [[ "$pv_arm" == mixed ]]; then
        pv_sizes=(448 672 896)
    fi
    mkdir -p "$pv_root/$pv_arm"
    local pv_common=(
        --data "$pv_data" --initial-weights "$pv_parent" --device cuda:0
        --batch 8 --seed 20261022 --learning-rate-scale 0.25
        --content-scales 1.0 --min-size 448 --max-size 1280
        --train-min-sizes "${pv_sizes[@]}"
    )
    .venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
        "${pv_common[@]}" --epochs 1 --smoke-steps 3 \
        --output "$pv_root/$pv_arm/smoke" \
        > "$pv_root/$pv_arm/smoke.log" 2>&1
    .venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
        "${pv_common[@]}" --epochs 15 \
        --output "$pv_root/$pv_arm/detector" \
        > "$pv_root/$pv_arm/training.log" 2>&1
}

test ! -e "$pv_root/control"
test ! -e "$pv_root/mixed"
printf 'waiting_gpu0\n' > "$pv_root/stage.txt"
while true; do
    pv_free=$(nvidia-smi -i 0 --query-gpu=memory.free \
        --format=csv,noheader,nounits)
    if (( pv_free >= 7000 )); then
        break
    fi
    sleep 30
done
sha256sum "$pv_parent" "$pv_data/manifest.json" \
    scripts/pipeline/train_manual_local_hotspots.py \
    scripts/pipeline/train_anythermal_detector.py \
    scripts/analysis/fit_anythermal_panel_judge.py \
    > "$pv_root/sources.sha256"
printf 'training_gpu0\n' > "$pv_root/stage.txt"
pv_train control &
pv_first=$!
pv_train mixed &
pv_second=$!
pv_failed=0
wait "$pv_first" || pv_failed=1
wait "$pv_second" || pv_failed=1
test "$pv_failed" -eq 0
for pv_arm in control mixed; do
    printf 'evaluating_%s\n' "$pv_arm" > "$pv_root/stage.txt"
    .venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
        --root "$pv_root/$pv_arm" --device cuda:0 \
        > "$pv_root/$pv_arm/evaluation.log" 2>&1
    .venv/bin/python -u -m scripts.analysis.evaluate_panel_views \
        --root "$pv_root/$pv_arm" --device cuda:0 \
        > "$pv_root/$pv_arm/held_views.log" 2>&1
done
printf 'complete\n' > "$pv_root/stage.txt"
