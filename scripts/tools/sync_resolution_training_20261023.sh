#!/usr/bin/env bash
# Syncs both matched-resolution arms without reading active checkpoints.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pv_host=richard@192.168.1.78
pv_relative=outputs/experiments/position_hotspots_20261023/resolution_training
pv_remote="/tmp2/richard/pv_detect/$pv_relative"
pv_local="$PWD/$pv_relative"
mkdir -p "$pv_local"
while true; do
    if ! rsync -a --timeout=30 --exclude='*.pt' \
        "$pv_host:$pv_remote/" "$pv_local/"; then
        sleep 30
        continue
    fi
    for pv_arm in control mixed; do
        if [[ -f "$pv_local/$pv_arm/detector/complete.json" ]] \
            && [[ ! -f "$pv_local/$pv_arm/detector/synced_last.sha256" ]]; then
            rsync -a --timeout=30 \
                "$pv_host:$pv_remote/$pv_arm/detector/last.pt" \
                "$pv_local/$pv_arm/detector/last.pt"
            pv_expected=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$pv_host" \
                "sha256sum $pv_remote/$pv_arm/detector/last.pt" | awk '{print $1}')
            pv_actual=$(sha256sum "$pv_local/$pv_arm/detector/last.pt" \
                | awk '{print $1}')
            test "$pv_expected" = "$pv_actual"
            printf '%s\n' "$pv_actual" \
                > "$pv_local/$pv_arm/detector/synced_last.sha256"
        fi
    done
    if [[ -f "$pv_local/stage.txt" ]] \
        && [[ $(cat "$pv_local/stage.txt") == complete ]]; then
        for pv_arm in control mixed; do
            test -s "$pv_local/$pv_arm/detector/synced_last.sha256"
            test -s "$pv_local/$pv_arm/held_view_evaluation/complete.json"
        done
        exit 0
    fi
    if ! pv_state=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$pv_host" \
        systemctl --user show pv-resolution-training-20261023.service \
        --property=ActiveState --value); then
        sleep 30
        continue
    fi
    if [[ "$pv_state" != active && "$pv_state" != activating ]]; then
        rsync -a --timeout=30 --exclude='*.pt' \
            "$pv_host:$pv_remote/" "$pv_local/"
        test "$(cat "$pv_local/stage.txt")" = complete || exit 1
    fi
    sleep 60
done
