"""Candidate pool for the 'Claude judges the hotspots' experiment.

Geometry = the polygons of #25 (every panel, 29304).  Votes = how many earlier submissions / models marked the matching polygon (IoU >= 0.5) as hotspot, plus
the stage-2 panel classifier scores.  Output: data/cache/vlm/pool.json  (list of {i, key, obj, votes, pc1, pc2, domain}) for panels with >= --min-votes.

    python scripts/analysis/vlm_pool.py --min-votes 2
"""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

SUBS = {"#22 v3big": "uploaded/final_official_IR_f1_640_transplantv3big_flipud_c0.1.json", "#24 v5": "uploaded/final_official_IR_f1_640_transplantv5area_flipud_c0.1.json",
        "#25 v6a": "uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json", "#26 v7p": "uploaded/final_official_IR_f1_640_transplantv7p_flipud_c0.1.json",
        "#27 v9": "uploaded/final_official_IR_f1_640_v9geo_ep32_c0.1.json", "v6b ep40": "candidates/final_official_IR_f1_640_transplantv6b_flipud_last_c0.1.json",
        "v6b ep20": "candidates/final_official_IR_f1_640_transplantv6b_flipud_c0.1.json", "v6a ep40": "candidates/final_official_IR_f1_640_transplantv6a_flipud_last_c0.1.json",
        "v7q ep40": "candidates/final_official_IR_f1_640_transplantv7q_flipud_last_c0.1.json", "A #19": "uploaded/final_official_A_gray_c0.1.json"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--min-votes", type=int, default=2); a = ap.parse_args(); base = json.load(open("outputs/submissions/" + SUBS["#25 v6a"]))
    z1 = np.load("outputs/predictions/panel_cls_pc_v1.npz", allow_pickle=True); z2 = np.load("outputs/predictions/panel_cls_pc_v2.npz", allow_pickle=True); rows = json.loads(str(z2["rows"])); p1, p2 = z1["p"], z2["p"]
    votes = np.zeros(len(rows), int); names = list(SUBS); vm = np.zeros((len(rows), len(names)), bool); idx = {(r["key"], r["obj"]): i for i, r in enumerate(rows)}
    for j, n in enumerate(names):
        sub = json.load(open("outputs/submissions/" + SUBS[n]))
        for k in sorted(x for x in sub if "/IR/" in x):
            hs = [Polygon(o["points"]).buffer(0) for o in sub[k] if o["label"] == "hotspot"]
            if not hs: continue
            ids = [(k, i) for i, o in enumerate(base[k]) if (k, i) in idx]; polys = [Polygon(base[k][i]["points"]).buffer(0) for _, i in ids]; tree = STRtree(polys)
            for h in hs:
                best = None
                for c in tree.query(h):
                    u = h.union(polys[c]).area; iou = h.intersection(polys[c]).area / u if u > 0 else 0
                    if iou >= 0.5 and (best is None or iou > best[0]): best = (iou, c)
                if best: vm[idx[ids[best[1]]], j] = True
    votes = vm.sum(1) + (p2 >= 0.3) + (p1 >= 0.9); keep = np.where(votes >= a.min_votes)[0]; Path("data/cache/vlm").mkdir(parents=True, exist_ok=True)
    pool = [{"i": int(i), "key": rows[i]["key"], "obj": rows[i]["obj"], "votes": int(votes[i]), "pc1": float(p1[i]), "pc2": float(p2[i]), "domain": rows[i]["domain"]} for i in keep]
    json.dump(pool, open("data/cache/vlm/pool.json", "w")); np.save("data/cache/vlm/votes_matrix.npy", vm)
    print("votes columns:", names + ["pc2>=0.3", "pc1>=0.9"]); print("per-model hotspots matched to a #25 polygon:", dict(zip(names, vm.sum(0).tolist())))
    print("panels with >=1 vote:", int((votes >= 1).sum()), "| >=2:", int((votes >= 2).sum()), "| >=3:", int((votes >= 3).sum()), "| >=5:", int((votes >= 5).sum()), "| pool size", len(pool), "(false-colour %d)" % sum(p["domain"] == "false-colour" for p in pool))


if __name__ == "__main__":
    main()
