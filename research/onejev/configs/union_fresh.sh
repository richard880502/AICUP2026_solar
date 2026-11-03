#!/usr/bin/env bash
set -euo pipefail
P=/tmp2/richard/pv_defect
W=/tmp2/richard/onejev_final
WS=$W/ws_text
cd $P
export PYTHONPATH=.
.venv/bin/python - <<PY
import json
cand = json.load(open("outputs/submissions/candidates/hybrid6_union_all_20261102.json"))
best = json.load(open("outputs/submissions/best/current.json"))
bh = {(k, json.dumps(o["points"])) for k, v in best.items() if "/IR/" in k for o in v if o["label"] == "hotspot"}
keys = set()
for k, v in cand.items():
    if "/IR/" in k and any(o["label"] == "hotspot" and (k, json.dumps(o["points"])) not in bh for o in v):
        keys.add(k); keys.add(k.replace("/IR/", "/EO/"))
json.dump({k: cand[k] for k in sorted(keys)}, open("$W/text_base_union.json", "w"), ensure_ascii=False)
print("trimmed base keys", len(keys))
PY
export VLLM_BASE_URL=http://192.168.1.79:8287/v1 VLLM_MODEL=/workspace/llm_model HF_HOME=/tmp2/richard/hf_cache PYTHONHASHSEED=20261021
curl --fail --silent --max-time 10 $VLLM_BASE_URL/models | head -c 80; echo
cd $WS
.venv/bin/python -u scripts/text/text_candidate.py --base $W/text_base_union.json --out $W/text_vlm_out_union.json --mode vlm 2>&1 | grep "identical\|chosen groups\|official check"
cd $P
.venv/bin/python - <<PY
import collections, hashlib, json, pathlib
from scripts.analysis import review_india_mil_submission as R
W = pathlib.Path("$W")
best = json.load(open("outputs/submissions/best/current.json"))
fresh = json.load(open(W / "text_vlm_out_union.json"))
bh = {(k, json.dumps(o["points"])) for k, v in best.items() if "/IR/" in k for o in v if o["label"] == "hotspot"}
fr = {(k, json.dumps(o["points"])): o["reason"] for k, v in fresh.items() for o in v if o["label"] == "hotspot"}
names = {r: "R%d" % i for i, (r, _) in enumerate(collections.Counter(o["reason"] for v in best.values() for o in v if o["label"] == "hotspot").most_common())}
for variant in ("gray", "all"):
    src = pathlib.Path("outputs/submissions/candidates/hybrid6_union_%s_20261102.json" % variant)
    out = json.load(open(src)); changed = new = 0; cats = collections.Counter()
    for k, v in out.items():
        if "/IR/" not in k: continue
        for o in v:
            key = (k, json.dumps(o["points"]))
            if o["label"] == "hotspot" and key not in bh:
                new += 1
                if key in fr and fr[key] != o["reason"]: o["reason"] = fr[key]; changed += 1
                cats[names.get(o["reason"], "?")] += 1
    dst = pathlib.Path("outputs/submissions/candidates/hybrid6b_union_%s_freshtext_20261102.json" % variant)
    assert not dst.exists(); dst.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    R.format_check(dst.resolve(), dst.with_suffix(".format.log"))
    total = collections.Counter(names.get(o["reason"], "?") for v in out.values() for o in v if o["label"] == "hotspot")
    print("%s: new hotspots %d, sentences changed %d, new-hotspot categories %s | all hotspots %s | format ok %s | sha %s" % (
        dst.name, new, changed, dict(sorted(cats.items())), dict(sorted(total.items())),
        "格式正確" in dst.with_suffix(".format.log").read_text(), hashlib.sha256(dst.read_bytes()).hexdigest()[:16]))
PY
