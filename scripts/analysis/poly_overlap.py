"""How much of a submission's hotspot set does the #29 hotspot set contain (polygon IoU >= 0.5, same image)?  Evaluation-only proxy for precision:  #29 keeps ~45 % of what
#25 predicted, so a model whose OWN confident hotspots are already inside #29 has fewer of the false-positive modes that #29 removed.

    python scripts/analysis/poly_overlap.py FILE.json [FILE2.json ...]   (optionally  --topn N  to keep the N most confident when the file carries per-object conf; otherwise all hotspots)
"""
import json
import sys

from shapely.geometry import Polygon
from shapely.strtree import STRtree

ref = json.load(open("outputs/submissions/uploaded/final_official_claude_judged_s2.json")); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
R = {k: [Polygon(o["points"]).buffer(0) for o in v if o["label"] == "hotspot"] for k, v in ref.items() if "/IR/" in k}; n29 = sum(len(v) for v in R.values())
print(f"reference #29: {n29} hotspots")
for f in sys.argv[1:]:
    d = json.load(open(f)); tot = hit = hit_fc = tot_fc = 0
    for k, v in d.items():
        if "/IR/" not in k: continue
        hs = [Polygon(o["points"]).buffer(0) for o in v if o["label"] == "hotspot"]; tree = STRtree(R[k]) if R[k] else None
        for h in hs:
            ok = False
            if tree is not None:
                for c in tree.query(h):
                    u = h.union(R[k][c]).area
                    if u > 0 and h.intersection(R[k][c]).area / u >= 0.5: ok = True; break
            tot += 1; hit += ok
            if k in cols: tot_fc += 1; hit_fc += ok
    print(f"{f.split('/')[-1][:70]:70s}: {tot:5d} hotspots, {hit:4d} inside #29 ({hit / max(tot, 1):.0%}) | false-colour {hit_fc}/{tot_fc} ({hit_fc / max(tot_fc, 1):.0%}) | recall of #29 {hit / n29:.0%}")
