#!/usr/bin/env bash
# Fits paired18-feature judges from completed primary caches, without GPUs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
pv_root="$PWD/outputs/experiments/manual_local_hotspots_20261022"
exec 9>"$pv_root/paired_judge.lock"
flock -n 9 || exit 1
trap 'printf "failed\n" > "$pv_root/paired_judge_stage.txt"' ERR
for pv_arm in control augmented; do
    printf 'waiting_%s_primary\n' "$pv_arm" > "$pv_root/paired_judge_stage.txt"
    while ! test -f "$pv_root/$pv_arm/evaluation/complete.json"; do
        pv_state=$(systemctl --user show \
            pv-manual-local-evaluate-v3-20261022.service \
            --property=ActiveState --value)
        if [[ "$pv_state" != active && "$pv_state" != activating ]]; then
            test -f "$pv_root/$pv_arm/evaluation/complete.json" || exit 1
        fi
        sleep 15
    done
    printf 'fitting_%s\n' "$pv_arm" > "$pv_root/paired_judge_stage.txt"
    .venv/bin/python -u -m scripts.analysis.fit_manual_paired_judge \
        --root "$pv_root/$pv_arm" \
        > "$pv_root/$pv_arm/paired_judge.log" 2>&1
done
printf 'completed\n' > "$pv_root/paired_judge_stage.txt"
