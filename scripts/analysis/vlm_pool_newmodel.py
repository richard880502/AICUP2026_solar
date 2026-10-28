"""Judging pool for the panels a NEW model flags as hotspot that were never viewed in the #29 judging (vlm_retest.viewed).
Each hotspot polygon of --cand is matched to the #25 base polygons (IoU >= 0.9, twins collapse to one panel); a panel already viewed is skipped.
Output data/cache/vlm/<--out> in the pool format of vlm_tiles.py (obj = #25 base object index).  Evaluation only - no training on these judgments.

    python scripts/analysis/vlm_pool_newmodel.py --cand outputs/submissions/candidates/final_official_v6a_solar_csd_hotspot_allmapped_c001_dedup.json --out pool4.json
    python scripts/analysis/vlm_tiles.py pool --pool-file pool4.json --prefix r4
"""
import argparse
import collections
import json
import sys

from shapely.geometry import Polygon
from shapely.strtree import STRtree

sys.path.insert(0, "scripts/analysis")
from vlm_retest import viewed  # noqa: E402

BASE = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cand", required=True); ap.add_argument("--out", default="pool4.json"); a = ap.parse_args()
    pool = json.load(open("data/cache/vlm/pool_order.json")); V = {(pool[n]["key"], pool[n]["obj"]) for n in viewed(pool)}; P = {(p["key"], p["obj"]): p for p in pool}
    base = json.load(open(BASE)); new = json.load(open(a.cand)); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); out = []; c = collections.Counter()
    for k in sorted(new):
        if "/IR/" not in k: continue
        B = [Polygon(o["points"]).buffer(0) for o in base[k]]; t = STRtree(B); seen = set()
        for o in new[k]:
            if o["label"] != "hotspot": continue
            p = Polygon(o["points"]).buffer(0)
            js = sorted(j for j in map(int, t.query(p)) if B[j].area > 0 and p.union(B[j]).area > 0 and p.intersection(B[j]).area / p.union(B[j]).area >= 0.9)
            if not js: c["no base match"] += 1; continue
            if any((k, j) in V for j in js): c["already viewed"] += 1; continue
            if seen & set(js): continue
            seen |= set(js); j = next((j for j in js if (k, j) in P), js[0]); q = P.get((k, j), {})
            out.append({"i": j, "key": k, "obj": j, "votes": q.get("votes", 0), "pc1": q.get("pc1", 0.0), "pc2": q.get("pc2", 0.0), "domain": "false-colour" if k in cols else "grey"}); c["new"] += 1
    json.dump(out, open(f"data/cache/vlm/{a.out}", "w")); print(dict(c), "| false-colour", sum(p["domain"] == "false-colour" for p in out))


if __name__ == "__main__":
    main()
