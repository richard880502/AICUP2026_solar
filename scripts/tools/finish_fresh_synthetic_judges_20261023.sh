#!/usr/bin/env bash
# Fits both nine-feature judges after the exact remote feature job succeeds.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD"
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_unit="pv-fresh-synthetic-features-20261023.service"
while ssh -o BatchMode=yes richard@192.168.1.78 \
    "systemctl --user is-active --quiet $pv_unit"; do
    sleep 20
done
pv_result=$(ssh -o BatchMode=yes richard@192.168.1.78 \
    "systemctl --user show $pv_unit -p Result --value")
test "$pv_result" = success
rsync -a richard@192.168.1.78:/tmp2/richard/pv_detect/outputs/experiments/position_hotspots_20261023/fresh_fit_feature_cache/ \
    "$pv_root/fresh_fit_feature_cache/"
for pv_arm in scored_parent multiscale; do
    test -f "$pv_root/fresh_fit_feature_cache/$pv_arm/complete.json"
    if [[ "$pv_arm" == scored_parent ]]; then
        pv_model="$PWD/outputs/experiments/manual_local_hotspots_20261022/augmented"
        pv_calibration="baseline"
    else
        pv_model="$pv_root/multiscale"
        pv_calibration="multiscale"
    fi
    .venv/bin/python -u -m scripts.analysis.fit_synthetic_panel_judge \
        --root "$pv_model" \
        --fit-predictions "$pv_root/fresh_fit_feature_cache/$pv_arm" \
        --cal-predictions "$pv_root/scale_comparison/$pv_calibration" \
        --fit-protocol data/processed/yolo/classifier_fresh_hotspots_20261023/protocol.json \
        --cal-protocol data/processed/yolo/position_hotspots_calibration_20261023/protocol.json \
        --output "$pv_root/fresh_synthetic_judge/$pv_arm" \
        > "$pv_root/fresh_synthetic_judge_$pv_arm.log" 2>&1
done
