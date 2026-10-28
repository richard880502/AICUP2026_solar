#!/usr/bin/env bash
# Runs three fixed-budget arms on GPU0; survives terminal disconnects via systemd.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_data="$PWD/data/processed/yolo/position_hotspots_20261023"
pv_parent="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented/detector/last.pt"
mkdir -p "$pv_root"
exec 9>"$pv_root/remote_run.lock"
flock -n 9 || exit 1
trap 'printf "failed\n" > "$pv_root/remote_stage.txt"' ERR
sha256sum --quiet -c "$pv_root/remote_bundle.sha256"

pv_wait_memory() {
    local pv_free
    while true; do
        pv_free=$(nvidia-smi -i 0 --query-gpu=memory.free \
            --format=csv,noheader,nounits)
        if (( pv_free >= $1 )); then
            return
        fi
        sleep 30
    done
}

pv_train_arm() {
    local pv_arm="$1"
    local pv_dataset="$pv_arm"
    local pv_scale_args=(--content-scales 1.0)
    mkdir -p "$pv_root/$pv_arm"
    test ! -e "$pv_root/$pv_arm/detector"
    if [[ "$pv_arm" == multiscale ]]; then
        pv_dataset=diverse
        pv_scale_args=(--content-scales 1.0 0.75 0.5)
    fi
    printf 'waiting_gpu0\n' > "$pv_root/$pv_arm/stage.txt"
    pv_wait_memory 3500
    printf 'smoke_gpu0\n' > "$pv_root/$pv_arm/stage.txt"
    .venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
        --data "$pv_data/datasets/$pv_dataset" \
        --output "$pv_root/$pv_arm/smoke" \
        --initial-weights "$pv_parent" --device cuda:0 \
        --epochs 1 --batch 8 --smoke-steps 2 \
        "${pv_scale_args[@]}" \
        > "$pv_root/$pv_arm/smoke.log" 2>&1
    printf 'training_gpu0\n' > "$pv_root/$pv_arm/stage.txt"
    .venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
        --data "$pv_data/datasets/$pv_dataset" \
        --output "$pv_root/$pv_arm/detector" \
        --initial-weights "$pv_parent" --device cuda:0 \
        --epochs 15 --batch 8 \
        "${pv_scale_args[@]}" \
        > "$pv_root/$pv_arm/training.log" 2>&1
    printf 'training_complete\n' > "$pv_root/$pv_arm/stage.txt"
}

# Two smoke/train workers fit in the verified >=7GB launch allowance.
printf 'waiting_gpu0_pair\n' > "$pv_root/remote_stage.txt"
pv_wait_memory 7000
printf 'training_diverse_multiscale\n' > "$pv_root/remote_stage.txt"
pv_train_arm diverse &
pv_first=$!
pv_train_arm multiscale &
pv_second=$!
pv_failed=0
wait "$pv_first" || pv_failed=1
wait "$pv_second" || pv_failed=1
test "$pv_failed" -eq 0
printf 'training_control\n' > "$pv_root/remote_stage.txt"
pv_train_arm control
for pv_arm in control diverse multiscale; do
    printf 'evaluating_%s\n' "$pv_arm" > "$pv_root/remote_stage.txt"
    pv_wait_memory 3500
    .venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
        --root "$pv_root/$pv_arm" --device cuda:0 \
        > "$pv_root/$pv_arm/evaluation.log" 2>&1
done
printf 'model_evaluation_complete\n' > "$pv_root/remote_stage.txt"
