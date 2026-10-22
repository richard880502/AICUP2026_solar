#!/usr/bin/env bash
# Pulls remote logs/results; copies immutable last.pt only after training ends.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pv_host=richard@192.168.1.78
pv_remote=/tmp2/richard/pv_detect/outputs/experiments/position_hotspots_20261023
pv_local="$PWD/outputs/experiments/position_hotspots_20261023"
mkdir -p "$pv_local"
exec 9>"$pv_local/sync.lock"
flock -n 9 || exit 1
while true; do
    if ! rsync -a --timeout=30 --exclude='*.pt' \
        "$pv_host:$pv_remote/" "$pv_local/"; then
        sleep 30
        continue
    fi
    for pv_arm in control diverse multiscale; do
        if [[ -f "$pv_local/$pv_arm/detector/complete.json" ]] \
            && [[ ! -f "$pv_local/$pv_arm/detector/last.pt" ]]; then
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
            printf 'SYNCED %s %s\n' "$pv_arm" "$pv_actual"
        fi
    done
    pv_state=$(cat "$pv_local/remote_stage.txt")
    if [[ "$pv_state" == model_evaluation_complete ]]; then
        for pv_arm in control diverse multiscale; do
            test -s "$pv_local/$pv_arm/detector/synced_last.sha256"
            test -s "$pv_local/$pv_arm/evaluation/complete.json"
        done
        if [[ -f "$pv_local/remote_scale_stage.txt" ]] \
            && [[ $(cat "$pv_local/remote_scale_stage.txt") == complete ]]; then
            printf 'remote_model_and_scale_evaluation_synced\n' \
                > "$pv_local/stage.txt"
            exit 0
        fi
    fi
    if [[ "$pv_state" == failed ]]; then
        printf 'remote_failed_logs_synced\n' > "$pv_local/stage.txt"
        exit 1
    fi
    sleep 60
done
