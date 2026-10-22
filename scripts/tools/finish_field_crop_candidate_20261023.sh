#!/usr/bin/env bash
# Syncs completed test evidence and exports exact whole-panel model decisions.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export PYTHONPATH="$PWD"
bash scripts/tools/sync_official_panel_crops_20261023.sh \
    pv-test-panel-crops-20261023.service test_features/complete.json
pv_root="$PWD/outputs/experiments/position_hotspots_20261023"
.venv/bin/python -u -m scripts.analysis.export_field_crop_fusion \
    --root "$pv_root/multiscale" \
    --judge "$pv_root/panel_crop_official/fusion" \
    --crops "$pv_root/panel_crop_official/test_features" \
    --geometry outputs/experiments/india_full_20261020/original_geometry_best_known_text.json \
    --scored outputs/submissions/best/manual_local15_text8287.json \
    --output "$pv_root/panel_crop_official/fusion/evaluation" \
    > "$pv_root/panel_crop_official/fusion/export.log" 2>&1
