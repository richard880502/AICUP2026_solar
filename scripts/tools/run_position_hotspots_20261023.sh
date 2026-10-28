#!/usr/bin/env bash
# Waits for GPU capacity, then runs matched frozen-encoder continuations.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_data="$PWD/data/processed/yolo/position_hotspots_20261023"
pv_parent="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
mkdir -p "$pv_root"
exec 9>"$pv_root/run.lock"
flock -n 9 || exit 1
trap 'printf "failed\n" > "$pv_root/stage.txt"' ERR
test -f "$pv_data/protocol.json"
test -f "$pv_parent"

pv_wait_device() {
    local pv_index
    while true; do
        pv_index=$(nvidia-smi --query-gpu=index,memory.free \
            --format=csv,noheader,nounits | awk -F, '$2 >= 3500 {print $1; exit}')
        if [[ -n "$pv_index" ]]; then
            printf 'cuda:%s' "$pv_index"
            return
        fi
        sleep 30
    done
}

for pv_arm in control diverse multiscale; do
    mkdir -p "$pv_root/$pv_arm"
    test ! -e "$pv_root/$pv_arm/detector"
    pv_data_arm="$pv_arm"
    pv_scale_args=(--content-scales 1.0)
    if [[ "$pv_arm" == multiscale ]]; then
        pv_data_arm=diverse
        pv_scale_args=(--content-scales 1.0 0.75 0.5)
    fi
    printf 'waiting_gpu_%s\n' "$pv_arm" > "$pv_root/stage.txt"
    pv_device=$(pv_wait_device)
    printf 'smoke_%s_%s\n' "$pv_arm" "$pv_device" > "$pv_root/stage.txt"
    .venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
        --data "$pv_data/datasets/$pv_data_arm" \
        --output "$pv_root/$pv_arm/smoke" \
        --initial-weights "$pv_parent" --device "$pv_device" \
        --epochs 1 --batch 8 --smoke-steps 2 \
        "${pv_scale_args[@]}" \
        > "$pv_root/$pv_arm/smoke.log" 2>&1
    printf 'training_%s_%s\n' "$pv_arm" "$pv_device" > "$pv_root/stage.txt"
    .venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
        --data "$pv_data/datasets/$pv_data_arm" \
        --output "$pv_root/$pv_arm/detector" \
        --initial-weights "$pv_parent" --device "$pv_device" \
        --epochs 15 --batch 8 \
        "${pv_scale_args[@]}" \
        > "$pv_root/$pv_arm/training.log" 2>&1
    printf 'evaluating_%s\n' "$pv_arm" > "$pv_root/stage.txt"
    .venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
        --root "$pv_root/$pv_arm" --device "$pv_device" \
        > "$pv_root/$pv_arm/evaluation.log" 2>&1
done
printf 'model_evaluation_complete\n' > "$pv_root/stage.txt"
