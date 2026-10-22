#!/usr/bin/env bash
# Evaluates completed epoch15 arms without repeating any training update.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pv_root="$PWD/outputs/experiments/manual_local_hotspots_20261022"
exec 9>"$pv_root/evaluation_v3.lock"
flock -n 9 || exit 1
trap 'printf "evaluation_failed\n" > "$pv_root/stage.txt"' ERR
for pv_arm in control augmented; do
    test "$(jq -r .epoch "$pv_root/$pv_arm/detector/complete.json")" = 15
    test "$(jq -r .encoder_unchanged "$pv_root/$pv_arm/detector/complete.json")" = true
    test -f "$pv_root/$pv_arm/detector/last.pt"
    if ! test -f "$pv_root/$pv_arm/evaluation/complete.json"; then
        printf 'evaluating_%s\n' "$pv_arm" > "$pv_root/stage.txt"
        .venv/bin/python -u -m scripts.analysis.evaluate_manual_local_hotspots \
            --root "$pv_root/$pv_arm" --device cuda:1 \
            > "$pv_root/$pv_arm/evaluation.log" 2>&1
    fi
done
printf 'model_evaluation_complete\n' > "$pv_root/stage.txt"
