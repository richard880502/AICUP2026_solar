#!/usr/bin/env bash
# Reuses the scored text procedure with an isolated, initially empty VLM cache.
set -euo pipefail
pv_project=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ $# -ne 3 ]]; then
    printf 'Usage: %s BASE_JSON OUTPUT_JSON RUN_DIRECTORY\n' "$0" >&2
    exit 2
fi
pv_base=$(realpath "$1")
pv_output=$(realpath -m "$2")
pv_run=$(realpath -m "$3")
pv_workspace="$pv_run/workspace"
test "$pv_base" != "$pv_output"
mkdir -p "$(dirname "$pv_output")"
mkdir -p "$pv_run"
exec 9>"$pv_run/run.lock"
flock -n 9 || exit 1
trap 'printf "failed\n" > "$pv_run/stage.txt"' ERR
if test -e "$pv_output"; then
    printf 'Output already exists: %s\n' "$pv_output" >&2
    exit 1
fi
mkdir -p "$pv_workspace/data/cache/text_vlm"
for pv_name in scripts aicup_pv_baseline outputs .venv; do
    if ! test -L "$pv_workspace/$pv_name"; then
        ln -s "$pv_project/$pv_name" "$pv_workspace/$pv_name"
    fi
done
for pv_name in external processed raw tiles; do
    if ! test -L "$pv_workspace/data/$pv_name"; then
        ln -s "$pv_project/data/$pv_name" "$pv_workspace/data/$pv_name"
    fi
done
for pv_cache in "$pv_project"/data/cache/*; do
    pv_name=${pv_cache##*/}
    if test "$pv_name" = text_vlm; then
        continue
    fi
    if ! test -L "$pv_workspace/data/cache/$pv_name"; then
        ln -s "$pv_cache" "$pv_workspace/data/cache/$pv_name"
    fi
done
export VLLM_BASE_URL=http://192.168.1.79:8287/v1
export VLLM_MODEL=/workspace/llm_model
export HF_HOME=/tmp2/richard/hf_cache
export PYTHONHASHSEED=20261021
pv_expected=$(jq '[.[][] | select(.label=="hotspot" or .label=="crack")] | length' "$pv_base")
pv_base_sha=$(sha256sum "$pv_base")
pv_base_sha=${pv_base_sha%% *}
if test -f "$pv_run/config.json"; then
    test "$(jq -r .base_sha256 "$pv_run/config.json")" = "$pv_base_sha"
    test "$(jq -r .output "$pv_run/config.json")" = "$pv_output"
    test "$(jq -r .url "$pv_run/config.json")" = "$VLLM_BASE_URL"
    test "$(jq -r .model "$pv_run/config.json")" = "$VLLM_MODEL"
else
    jq -n --arg base "$pv_base" --arg sha "$pv_base_sha" \
        --arg output "$pv_output" --arg url "$VLLM_BASE_URL" \
        --arg model "$VLLM_MODEL" --arg started "$(date --iso-8601=seconds)" \
        --argjson expected "$pv_expected" \
        '{base:$base,base_sha256:$sha,output:$output,url:$url,model:$model,
          started_at:$started,concurrency:8,expected_anomalies:$expected,
          hotspot_selection_changed:false,fresh_cache_namespace:true}' \
        > "$pv_run/config.json"
fi
curl --fail --silent --show-error --max-time 10 \
    "$VLLM_BASE_URL/models" > "$pv_run/models.json"
printf '%s inference_running\n' "$(date --iso-8601=seconds)" > "$pv_run/stage.txt"
cd "$pv_workspace"
.venv/bin/python -u scripts/text/text_candidate.py \
    --base "$pv_base" --out "$pv_output" --mode vlm \
    > "$pv_run/vlm.log" 2>&1
pv_structure_filter='with_entries(.value |= map(del(.reason)))'
pv_base_structure=$(jq -cS "$pv_structure_filter" "$pv_base" | sha256sum)
pv_new_structure=$(jq -cS "$pv_structure_filter" "$pv_output" | sha256sum)
test "$pv_base_structure" = "$pv_new_structure"
pv_structure_sha=${pv_new_structure%% *}
.venv/bin/python "$pv_project/data/raw/9_16_train_set/make_submission.py" \
    --check "$pv_output" \
    --test-images "$pv_project/data/processed/test_images.csv" \
    > "$pv_run/format.log" 2>&1
pv_output_sha=$(sha256sum "$pv_output")
pv_output_sha=${pv_output_sha%% *}
pv_cache_count=$(find "$pv_workspace/data/cache/text_vlm" \
    -maxdepth 1 -type f -name 'test_*.json' -printf '.' | wc -c)
test "$pv_cache_count" -eq "$pv_expected"
jq -s '{answers:length,unparseable:(map(select(.group==null))|length),
    groups:(group_by(.group)|map({group:.[0].group,count:length}))}' \
    "$pv_workspace"/data/cache/text_vlm/test_*.json > "$pv_run/answer_groups.json"
jq -n --arg path "$pv_output" --arg sha "$pv_output_sha" \
    --arg structure "$pv_structure_sha" --argjson count "$pv_cache_count" \
    --slurpfile answers "$pv_run/answer_groups.json" \
    '{complete:true,path:$path,sha256:$sha,anomaly_answers:$count,
      geometry_labels_order_and_other_fields_preserved:true,
      structure_sha256:$structure,official_format_exit:0,
      answer_summary:$answers[0]}' \
    > "$pv_run/audit.json"
printf '%s completed\n' "$(date --iso-8601=seconds)" > "$pv_run/stage.txt"
