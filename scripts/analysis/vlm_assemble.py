"""Assemble the 'Claude judged' hotspot submission.

Judgments: data/cache/vlm/judg/NNN.json (first 8 pool montages, tile numbers = pool index) and sNNN.json (votes>=4 subset, tile numbers = pool index).
Scores 0-3 (0 = not listed).  The pool is panels with >=2 votes; panels outside the pool are scored 0 (judged not hotspot) apart from nothing - no fallback to the models.
Final hotspot = my score >= --min-score; ties are not broken by the models here (that would defeat the experiment).  Panel geometry = #25 polygons; every polygon that is
not a hotspot is written as solar_panel.

    python scripts/analysis/vlm_assemble.py --min-score 2
"""
import argparse
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--min-score", type=int, default=2); ap.add_argument("--name", default="claude_judged"); a = ap.parse_args()
    pool = json.load(open("data/cache/vlm/pool_order.json")); J = {}
    for f in sorted(glob.glob("data/cache/vlm/judg/*.json")):
        for k, v in json.load(open(f)).items(): J[int(k)] = max(J.get(int(k), 0), int(v))
    scored = len(J); sel = [n for n, s in J.items() if s >= a.min_score]; sub = json.load(open(BASE)); reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot")
    cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); chosen = {(pool[n]["key"], pool[n]["obj"]) for n in sel}; out = {k: v for k, v in sub.items() if "/IR/" not in k}
    for k in (x for x in sub if "/IR/" in x): out[k] = [{"label": "hotspot", "points": o["points"], "reason": reason} if (k, j) in chosen else {"label": "solar_panel", "points": o["points"]} for j, o in enumerate(sub[k])]
    nh = len(chosen); nc = sum(k in cols for k, _ in chosen); vm = np.load("data/cache/vlm/votes_matrix.npy"); votes = np.array([pool[n]["votes"] for n in sel])
    print(f"pool {len(pool)}, judged-with-score {scored}, min score {a.min_score}: {nh} hotspots (false-colour {nc}, grey {nh - nc}); mean model votes of my picks {votes.mean():.1f}; scores: " + str({s: sum(1 for v in J.values() if v == s) for s in (1, 2, 3)}))
    from shapely.geometry import Polygon
    base_h = {(k, j) for k in sub if "/IR/" in k for j, o in enumerate(sub[k]) if o["label"] == "hotspot"}; print(f"shared with #25: {len(chosen & base_h)} of {nh}; #25 hotspots I dropped: {len(base_h - chosen)}")
    src = f"outputs/predictions/det_{a.name}_s{a.min_score}.json"; cand = f"outputs/submissions/candidates/final_official_{a.name}_s{a.min_score}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
    rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode; print("official check exit", rc, "->", cand)


if __name__ == "__main__":
    main()
