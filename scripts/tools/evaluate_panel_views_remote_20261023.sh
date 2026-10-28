#!/usr/bin/env bash
# Runs fixed-threshold historical gray/colour and size diagnostics on GPU0.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_output="$pv_root/held_view_comparison"
mkdir -p "$pv_output"
trap 'printf "failed\n" > "$pv_output/stage.txt"' ERR

pv_evaluate() {
    local pv_arm="$1"
    local pv_source="$pv_root/$pv_arm"
    if [[ "$pv_arm" == baseline ]]; then
        pv_source="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented"
    fi
    while true; do
        local pv_free
        pv_free=$(nvidia-smi -i 0 --query-gpu=memory.free \
            --format=csv,noheader,nounits)
        if (( pv_free >= 3500 )); then
            break
        fi
        sleep 30
    done
    printf 'evaluating_%s\n' "$pv_arm" > "$pv_output/stage.txt"
    .venv/bin/python -u -m scripts.analysis.evaluate_panel_views \
        --root "$pv_source" --output "$pv_output/$pv_arm" --device cuda:0 \
        > "$pv_output/$pv_arm.log" 2>&1
}

for pv_arm in baseline diverse multiscale; do
    pv_evaluate "$pv_arm"
done
printf 'waiting_highres_evaluation\n' > "$pv_output/stage.txt"
while [[ ! -f "$pv_root/diverse_highres/evaluation/complete.json" ]]; do
    if ! systemctl --user is-active --quiet pv-highres-position-20261023.service; then
        test -f "$pv_root/diverse_highres/evaluation/complete.json"
    fi
    sleep 30
done
pv_evaluate diverse_highres
printf 'complete\n' > "$pv_output/stage.txt"
