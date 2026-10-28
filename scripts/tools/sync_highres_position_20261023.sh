#!/usr/bin/env bash
# Mirrors metadata while active and verifies the terminal final checkpoint.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
pv_host=richard@192.168.1.78
pv_arm=${1:-outputs/experiments/position_hotspots_20261023/diverse_highres}
pv_unit=${2:-pv-highres-position-20261023.service}
pv_remote="/tmp2/richard/pv_detect/$pv_arm"
pv_local="$PWD/$pv_arm"
mkdir -p "$pv_local"
pv_terminal="$pv_local/evaluation/complete.json"
if [[ "${3:-}" == held ]]; then
    pv_terminal="$pv_local/held_view_evaluation/complete.json"
fi
while true; do
    if ! rsync -a --timeout=30 --exclude='*.pt' \
        "$pv_host:$pv_remote/" "$pv_local/"; then
        sleep 30
        continue
    fi
    if [[ -f "$pv_terminal" ]]; then
        rsync -a --timeout=30 "$pv_host:$pv_remote/detector/last.pt" \
            "$pv_local/detector/last.pt"
        pv_expected=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$pv_host" \
            "sha256sum $pv_remote/detector/last.pt" | awk '{print $1}')
        pv_actual=$(sha256sum "$pv_local/detector/last.pt" | awk '{print $1}')
        test "$pv_expected" = "$pv_actual"
        printf '%s\n' "$pv_actual" > "$pv_local/detector/synced_last.sha256"
        exit 0
    fi
    if ! pv_state=$(ssh -o BatchMode=yes -o ConnectTimeout=8 "$pv_host" \
        systemctl --user show "$pv_unit" \
        --property=ActiveState --value); then
        sleep 30
        continue
    fi
    if [[ "$pv_state" != active && "$pv_state" != activating ]]; then
        rsync -a --timeout=30 --exclude='*.pt' \
            "$pv_host:$pv_remote/" "$pv_local/"
        test -f "$pv_terminal" || exit 1
    fi
    sleep 60
done
