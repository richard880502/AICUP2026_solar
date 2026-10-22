#!/usr/bin/env bash
# Uses the same held scenes and fixed input geometry after training succeeds.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_arm="$pv_root/pixel_balanced"
pv_unit="pv-pixel-balanced-hotspots-20261023.service"
while systemctl --user is-active --quiet "$pv_unit"; do
    sleep 20
done
test "$(systemctl --user show "$pv_unit" -p Result --value)" = success
test -f "$pv_arm/evaluation/complete.json"
.venv/bin/python -u -m scripts.analysis.evaluate_panel_views \
    --root "$pv_arm" --device cuda:0 > "$pv_arm/held_views.log" 2>&1
.venv/bin/python -u -m scripts.analysis.evaluate_position_scales \
    --weights "$pv_arm/detector/last.pt" --device cuda:0 \
    --protocol data/processed/yolo/position_hotspots_calibration_20261023/protocol.json \
    --output "$pv_arm/original_scale_calibration" \
    > "$pv_arm/original_scale_calibration.log" 2>&1
for pv_name in multiscale pixel_balanced; do
    .venv/bin/python -u -m scripts.analysis.evaluate_position_scales \
        --weights "$pv_root/$pv_name/detector/last.pt" --device cuda:0 \
        --protocol "$pv_arm/remote_pixel_calibration_protocol.json" \
        --output "$pv_arm/pixel_scale_calibration/$pv_name" \
        > "$pv_arm/pixel_scale_$pv_name.log" 2>&1
done
printf 'complete\n' > "$pv_arm/diagnostic_stage.txt"
