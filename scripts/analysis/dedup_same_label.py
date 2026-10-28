"""Drop near-identical IR objects that carry the SAME label (hotspot-hotspot, solar_panel-solar_panel; polygon IoU >= --iou, first one kept).
hotspot-solar_panel twins are kept: one of the two can always match the true label, so the twin works as a hedge.
Under one-to-one matching a same-label duplicate can never be a true positive, so it only adds false positives.  Nothing else changes.

    python scripts/analysis/dedup_same_label.py --source FILE.json --output OUT.json [--iou 0.9] [--labels hotspot solar_panel] [--modal IR]
"""
import argparse
import collections
import json

from shapely.geometry import Polygon
from shapely.strtree import STRtree


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--output", required=True); ap.add_argument("--iou", type=float, default=0.9)
    ap.add_argument("--labels", nargs="+", default=["hotspot", "solar_panel"]); ap.add_argument("--modal", nargs="+", default=["IR"]); a = ap.parse_args()
    s = json.load(open(a.source)); out = {}; dropped = collections.Counter()
    for k, v in s.items():
        if not any(f"/{m}/" in k for m in a.modal): out[k] = v; continue
        P = [Polygon(o["points"]).buffer(0) for o in v]; t = STRtree(P); drop = set()
        for i, p in enumerate(P):
            if i in drop or v[i]["label"] not in a.labels or p.area <= 0: continue
            for j in map(int, t.query(p)):
                if j <= i or j in drop or v[j]["label"] != v[i]["label"] or P[j].area <= 0: continue
                if p.intersection(P[j]).area / p.union(P[j]).area >= a.iou: drop.add(j); dropped[v[j]["label"]] += 1
        out[k] = [o for i, o in enumerate(v) if i not in drop]
    json.dump(out, open(a.output, "w"), ensure_ascii=False)
    n = lambda d, lab: sum(o["label"] == lab for k, vv in d.items() if "/IR/" in k for o in vv)
    print(f"dropped {dict(dropped)} | IR hotspot {n(s, 'hotspot')} -> {n(out, 'hotspot')}, IR solar_panel {n(s, 'solar_panel')} -> {n(out, 'solar_panel')}")


if __name__ == "__main__":
    main()
