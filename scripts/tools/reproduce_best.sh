#!/usr/bin/env bash
# Rebuilds the best submission (K1, total 0.855870) from the saved inputs on this
# machine and checks every SHA-256. CPU only; nothing in the project is written.
# Usage: scripts/tools/reproduce_best.sh [COPY_K1_TO]
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
python="$root/.venv/bin/python"
work=$(mktemp -d "${TMPDIR:-/tmp}/pv_repro.XXXXXX")
trap 'rm -rf "$work"' EXIT

subs=outputs/submissions
exps=outputs/experiments
mkdir -p "$work/$subs/best" "$work/$subs/candidates" "$work/$subs/uploaded" \
    "$work/$exps" "$work/probe" "$work/snap"

link() {
    [[ -e "$root/$1" ]] || { echo "missing input: $1" >&2; exit 1; }
    ln -s "$root/$1" "$work/$1"
}
check() {
    local got
    got=$(sha256sum "$1" | cut -d' ' -f1)
    [[ "$got" == "$2" ]] || { echo "MISMATCH $3: $got" >&2; exit 1; }
    echo "ok  $3  $2"
}

for dir in data scripts pvdefect; do link "$dir"; done
for name in hybrid3_eoeps0002_ireps0001 manual_local15_text8287; do
    link "$subs/best/$name.json"
done
for name in hybrid5_gray_ens_ft_20261102 \
    hybrid6b_union_all_freshtext_20261102 ens17_text8287 \
    final_official_joint_allmapped_c001_20261021_text_vlm_8287 \
    a2_gray05_colour05_vlm joint_gray01; do
    link "$subs/candidates/$name.json"
done
link "$subs/uploaded/final_official_anythermal_original_plus_residual_rbf_20261019_text_vlm.json"
for item in test_IR_false_colour_images.json onejev_test_20261102 \
    india_full_20261020 lb_probe_20261023 manual_local_hotspots_20261022 \
    opus_geo_20261124; do
    link "$exps/$item"
done
for name in load sel blob2 build; do
    cp "$root/research/opus_probe_20261115/scripts/$name.py.txt" \
        "$work/probe/$name.py"
done
ln -s "$root/$exps/opus_probe_20261115/table.pkl" "$work/probe/table.pkl"
for name in apply_snap snap3; do
    cp "$root/research/opus_panel_20261117/scripts/$name.py.txt" \
        "$work/snap/$name.py"
done
cp "$root/research/opus_hot_20261124/scripts/build_crackadd.py.txt" \
    "$work/build_crackadd.py"

cd "$work"
export PYTHONPATH="$work" OMP_NUM_THREADS=4

manual="$exps/manual_local_hotspots_20261022/augmented"
"$python" -m scripts.text.replay_cached_text \
    --base "$manual/evaluation/candidate_model.json" \
    --cache "$manual/text8287/workspace/data/cache/text_vlm" \
    --sentences "$manual/text8287/sentences.json" \
    --out manual_local15.json \
    --expected-sha 6dc9354bfcea786d194161fb5c60a0d2881130cd6b5a1924015e029a3503cee9 \
    >/dev/null
check manual_local15.json \
    6dc9354bfcea786d194161fb5c60a0d2881130cd6b5a1924015e029a3503cee9 \
    manual_local15

probe="$exps/lb_probe_20261023"
"$python" -m scripts.analysis.build_crossfit_hybrid --roots \
    "$probe/crossfit/outputs/experiments/crossfit_real_20261023" \
    "$probe/crossfitB/outputs/experiments/crossfit_real_seedB_20261024" \
    "$probe/crossfitCD/outputs/experiments/crossfit_real_seedC_20261024" \
    "$probe/crossfitCD/outputs/experiments/crossfit_real_seedD_20261024" \
    --protocol "$probe/crossfit/data/processed/yolo/crossfit_real_20261023/protocol.json" \
    --output hybrid3.json >/dev/null
check hybrid3.json \
    52c82f2f9b0eaa34db0b2ed71e8d19d2137270106de47b4da53b80a650cb4903 hybrid3

# The next step (outline redraw) needs a GPU, so its saved result is used.
check "$subs/best/hybrid3_eoeps0002_ireps0001.json" \
    15d3ee2c85271c78fb6d885abdb0308d2b7edf08596bf47f3527f4efa5da92cc \
    "hybrid3 redrawn (saved)"

a1="$subs/candidates/opus_A1_colourAdd147_inherit_20261115.json"
"$python" probe/blob2.py "$work/probe" >/dev/null
"$python" probe/build.py "$work/probe" >/dev/null
check "$a1" \
    f9eaf17da6f10953701c0c30569e0e1ea9ace1a332ce147af54eecc67d46a1a3 A1

a1g="$subs/best/opus_A1g_snapEOIR_20261117.json"
"$python" snap/apply_snap.py "$a1" "$a1g" both >/dev/null
check "$a1g" \
    861a702acd73cc57a9afe3f4c7aeba1f1fc526104c492b01833a25d7927e9967 A1g

"$python" build_crackadd.py 0.8 k1 >/dev/null
check "$subs/candidates/k1.json" \
    da7a4f48f6e8b23321cc63b6694debf7829b77657a08c569acaf60a61f2dc013 \
    "K1 (best, 0.855870)"

if [[ $# -gt 0 ]]; then
    cp "$work/$subs/candidates/k1.json" "$(cd "$OLDPWD" && realpath -m "$1")"
fi
