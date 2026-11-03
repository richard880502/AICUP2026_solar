#!/usr/bin/env bash
set -euo pipefail
P=/tmp2/richard/pv_defect
W=/tmp2/richard/onejev_final
WS=$W/ws_text
mkdir -p $WS/data/cache/text_vlm
for n in scripts aicup_pv_baseline outputs .venv; do [ -L $WS/$n ] || ln -s $P/$n $WS/$n; done
for n in external processed raw tiles; do [ -L $WS/data/$n ] || ln -s $P/data/$n $WS/data/$n; done
for c in $P/data/cache/*; do n=${c##*/}; [ "$n" = text_vlm ] && continue; [ -L $WS/data/cache/$n ] || ln -s $c $WS/data/cache/$n; done
cd $P
.venv/bin/python - <<PY
import json
cand = json.load(open("outputs/submissions/candidates/hybrid5_gray_ens_ft_20261102.json"))
best = json.load(open("outputs/submissions/best/current.json"))
bh = {(k, json.dumps(o["points"])) for k, v in best.items() if "/IR/" in k for o in v if o["label"] == "hotspot"}
keys = set()
for k, v in cand.items():
    if "/IR/" in k and any(o["label"] == "hotspot" and (k, json.dumps(o["points"])) not in bh for o in v):
        keys.add(k); keys.add(k.replace("/IR/", "/EO/"))
json.dump({k: cand[k] for k in sorted(keys)}, open("$W/text_base.json", "w"), ensure_ascii=False)
print("trimmed base keys", len(keys))
PY
export VLLM_BASE_URL=http://192.168.1.79:8287/v1 VLLM_MODEL=/workspace/llm_model HF_HOME=/tmp2/richard/hf_cache PYTHONHASHSEED=20261021
curl --fail --silent --max-time 10 $VLLM_BASE_URL/models | head -c 120; echo
cd $WS
.venv/bin/python -u scripts/text/text_candidate.py --base $W/text_base.json --out $W/text_vlm_out.json --mode vlm 2>&1 | tail -12
