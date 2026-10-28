#!/usr/bin/env bash
# Preserves finished evidence and audits whole-panel behavior on local CPU.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD"
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
pv_arm="$pv_root/pixel_balanced"
pv_remote="/tmp2/richard/pv_detect/outputs/experiments/position_hotspots_20261023/pixel_balanced"
pv_unit="pv-pixel-balanced-diagnostics-20261023.service"
while ssh -o BatchMode=yes richard@192.168.1.78 \
    "systemctl --user is-active --quiet $pv_unit"; do
    sleep 20
done
test "$(ssh -o BatchMode=yes richard@192.168.1.78 \
    "systemctl --user show $pv_unit -p Result --value")" = success
rsync -a "richard@192.168.1.78:$pv_remote/" "$pv_arm/"
pv_expected=$(ssh -o BatchMode=yes richard@192.168.1.78 \
    "sha256sum $pv_remote/detector/last.pt" | cut -d ' ' -f1)
pv_actual=$(sha256sum "$pv_arm/detector/last.pt" | cut -d ' ' -f1)
test "$pv_expected" = "$pv_actual"
sha256sum "$pv_arm/detector/last.pt" > "$pv_arm/synced_last.sha256"
.venv/bin/python -u -m scripts.analysis.synthetic_panel_stress \
    --root "$pv_arm" --predictions "$pv_arm/original_scale_calibration" \
    --protocol data/processed/yolo/position_hotspots_calibration_20261023/protocol.json \
    --output "$pv_arm/whole_panel_stress_original" \
    > "$pv_arm/whole_panel_stress_original.log" 2>&1
for pv_name in multiscale pixel_balanced; do
    .venv/bin/python -u -m scripts.analysis.synthetic_panel_stress \
        --root "$pv_root/$pv_name" \
        --predictions "$pv_arm/pixel_scale_calibration/$pv_name" \
        --protocol data/processed/yolo/pixel_balanced_hotspots_calibration_20261023/protocol.json \
        --output "$pv_arm/whole_panel_pixel_stress/$pv_name" \
        > "$pv_arm/whole_panel_pixel_stress_$pv_name.log" 2>&1
done
printf 'complete\n' > "$pv_arm/local_diagnostic_stage.txt"
