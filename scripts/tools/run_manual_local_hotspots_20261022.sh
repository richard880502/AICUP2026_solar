#!/usr/bin/env bash
# Runs a bounded synthetic-local treatment and matched continuation control.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pv_root="$PWD/outputs/experiments/manual_local_hotspots_20261022"
pv_data="$PWD/data/processed/yolo/manual_local_hotspots_20261022"
mkdir -p "$pv_root"
exec 9>"$pv_root/run.lock"
flock -n 9 || exit 1
trap 'printf "failed\n" > "$pv_root/stage.txt"' ERR
test -f "$pv_data/protocol.json"
pv_pids=()
printf 'training_both_arms\n' > "$pv_root/stage.txt"
for pv_arm in augmented control; do
    mkdir -p "$pv_root/$pv_arm"
    .venv/bin/python -u -m scripts.pipeline.train_manual_local_hotspots \
        --data "$pv_data/datasets/$pv_arm" \
        --output "$pv_root/$pv_arm/detector" \
        --device cuda:1 --epochs 15 --batch 8 \
        > "$pv_root/$pv_arm/training.log" 2>&1 &
    pv_pids+=("$!")
    printf '%s\n' "$!" > "$pv_root/$pv_arm/training.pid"
done
pv_failed=0
for pv_pid in "${pv_pids[@]}"; do
    wait "$pv_pid" || pv_failed=1
done
test "$pv_failed" -eq 0
for pv_arm in control augmented; do
    printf 'evaluating_%s\n' "$pv_arm" > "$pv_root/stage.txt"
    .venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
        --root "$pv_root/$pv_arm" --device cuda:1 \
        > "$pv_root/$pv_arm/evaluation.log" 2>&1
done
printf 'model_evaluation_complete\n' > "$pv_root/stage.txt"
