"""Rank every submission file by its agreement with the #29 hotspot set (polygon IoU >= 0.5): proxy-F1 = 2*hits/(N + n29), share of the file inside #29, recall of #29.  Evaluation-only proxy;
checks how well it tracks the leaderboard over the uploaded single-model files.   python scripts/analysis/rank_by_agreement.py"""
import glob
import json
import os

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

ref = json.load(open("outputs/submissions/uploaded/final_official_claude_judged_s2.json"))
R = {k: [Polygon(o["points"]).buffer(0) for o in v if o["label"] == "hotspot"] for k, v in ref.items() if "/IR/" in k}; T = {k: STRtree(v) for k, v in R.items() if v}; n29 = sum(len(v) for v in R.values())
known = {"final_official_IR_f1_640_transplantv3big_flipud_c0.1.json": 0.3246, "final_official_IR_f1_640_transplantv5area_flipud_c0.1.json": 0.3318, "final_official_IR_f1_640_transplantv6a_flipud_c0.1.json": 0.3492,
         "final_official_IR_f1_640_transplantv4balall_flipud_c0.1.json": 0.2763, "final_official_IR_f1_640_transplantv7p_flipud_c0.1.json": 0.2828, "final_official_IR_f1_640_v9geo_ep32_c0.1.json": 0.2999,
         "final_official_IR_f1_640_transplantv2_flipud_c0.1.json": 0.3066, "final_official_A_gray_c0.1.json": 0.219, "final_official_fuse_v6a_v9ep32_union.json": 0.3153, "final_official_IR_f1_640_shuffle_flipud_c0.1.json": 0.2215,
         "final_official_claude_judged_plus_blind_s3.json": 0.4222, "final_official_claude_judged_s2.json": 0.4295}
rows = []
for f in sorted(glob.glob("outputs/submissions/uploaded/*.json") + glob.glob("outputs/submissions/candidates/*.json")):
    b = os.path.basename(f)
    try: d = json.load(open(f))
    except Exception: continue
    tot = hit = 0
    for k, v in d.items():
        if not isinstance(v, list) or "/IR/" not in k: continue
        tree = T.get(k)
        for o in v:
            if o.get("label") != "hotspot": continue
            h = Polygon(o["points"]).buffer(0); tot += 1
            if tree is not None:
                for c in tree.query(h):
                    u = h.union(R[k][c]).area
                    if u > 0 and h.intersection(R[k][c]).area / u >= 0.5: hit += 1; break
    if tot: rows.append((2 * hit / (tot + n29), hit / tot, hit / n29, tot, known.get(b), b))
rows.sort(key=lambda r: -r[0])
print("proxy-F1 vs #29 | share inside #29 | recall of #29 | N | leaderboard hotspot | file")
for r in rows[:25]: print(f"{r[0]:.3f} | {r[1]:.0%} | {r[2]:.0%} | {r[3]:5d} | {r[4] if r[4] else '-'} | {r[5][:80]}")
k = [(r[0], r[4]) for r in rows if r[4] and 'judged' not in r[5]]; print("\nPearson(proxy-F1, leaderboard hotspot) over", len(k), "uploaded model files (excluding the Claude-judged ones): %.2f" % np.corrcoef([a for a, _ in k], [b for _, b in k])[0, 1])
