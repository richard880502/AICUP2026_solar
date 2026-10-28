"""Relabel the #25 polygons with any per-panel test score (outputs/predictions/panel_cls_<name>.npz): the N best become hotspots, the rest solar_panel.  No GPU needed.
    python scripts/analysis/score_candidate.py --name anythermal --n 746
"""
import argparse
import json
import subprocess
import sys

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, nargs="+", default=[746]); a = ap.parse_args()
z = np.load(f"outputs/predictions/panel_cls_{a.name}.npz", allow_pickle=True); p = z["p"]; rows = json.loads(str(z["rows"]))
sub = json.load(open("outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json")); reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot"); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
scored = {(r["key"], r["obj"]) for r in rows}
for n in a.n:
    chosen = {(rows[i]["key"], rows[i]["obj"]) for i in np.argsort(-p)[:n]}; out = {k: v for k, v in sub.items() if "/IR/" not in k}
    for k in (x for x in sub if "/IR/" in x): out[k] = [{"label": "hotspot", "points": o["points"], "reason": reason} if (k, j) in chosen else {"label": "solar_panel", "points": o["points"]} if (k, j) in scored else o for j, o in enumerate(sub[k])]
    src = f"outputs/predictions/det_score_{a.name}_top{n}.json"; cand = f"outputs/submissions/candidates/final_official_score_{a.name}_top{n}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
    rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode; nc = sum(k in cols for k, _ in chosen)
    print(f"{a.name} top{n}: {len(chosen)} hotspots (false-colour {nc}, grey {len(chosen) - nc}); official check exit {rc}; {cand}")
