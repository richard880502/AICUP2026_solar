#!/usr/bin/env bash
# Waits for the exact feature/classifier job; never restarts a live worker.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pv_unit="${1:-pv-official-panel-crops-20261023.service}"
pv_complete="${2:-multiscale/complete.json}"
while ssh -o BatchMode=yes richard@192.168.1.78 \
    "systemctl --user is-active --quiet $pv_unit"; do
    sleep 20
done
test "$(ssh -o BatchMode=yes richard@192.168.1.78 \
    "systemctl --user show $pv_unit -p Result --value")" = success
pv_root="outputs/experiments/position_hotspots_20261023/panel_crop_official"
rsync -a "richard@192.168.1.78:/tmp2/richard/pv_detect/$pv_root/" "$pv_root/"
test -f "$pv_root/$pv_complete"
