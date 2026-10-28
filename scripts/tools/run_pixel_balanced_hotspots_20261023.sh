#!/usr/bin/env bash
# Changes only point-support sizes relative to the matched multiscale arm.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3
export OPENBLAS_NUM_THREADS=1
pv_root="$PWD/outputs/experiments/position_hotspots_20261023/pixel_balanced"
pv_data="$PWD/data/processed/yolo/pixel_balanced_hotspots_20261023/datasets/diverse"
pv_parent="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
mkdir -p "$pv_root"
exec 9>"$pv_root/run.lock"
flock -n 9 || exit 1
trap 'printf "failed\n" > "$pv_root/stage.txt"' ERR
sha256sum --quiet -c "$pv_root/bundle.sha256"
test ! -e "$pv_root/detector"
while true; do
    pv_free=$(nvidia-smi -i 0 --query-gpu=memory.free \
        --format=csv,noheader,nounits)
    if (( pv_free >= 3500 )); then
        break
    fi
    printf 'waiting_gpu0\n' > "$pv_root/stage.txt"
    sleep 30
done
printf 'smoke_gpu0\n' > "$pv_root/stage.txt"
.venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
    --data "$pv_data" --output "$pv_root/smoke" \
    --initial-weights "$pv_parent" --device cuda:0 \
    --epochs 1 --batch 8 --smoke-steps 2 --seed 20261022 \
    --learning-rate-scale 0.25 --content-scales 1.0 0.75 0.5 \
    --min-size 448 --max-size 640 > "$pv_root/smoke.log" 2>&1
printf 'training_gpu0\n' > "$pv_root/stage.txt"
.venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
    --data "$pv_data" --output "$pv_root/detector" \
    --initial-weights "$pv_parent" --device cuda:0 \
    --epochs 15 --batch 8 --seed 20261022 --learning-rate-scale 0.25 \
    --content-scales 1.0 0.75 0.5 --min-size 448 --max-size 640 \
    > "$pv_root/training.log" 2>&1
printf 'fitting_native_judge_gpu0\n' > "$pv_root/stage.txt"
.venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
    --root "$pv_root" --device cuda:0 > "$pv_root/evaluation.log" 2>&1
printf 'complete\n' > "$pv_root/stage.txt"
