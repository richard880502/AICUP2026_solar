"""Fuse the hotspot predictions of two IR models on the test set and keep a fixed number.

Hotspot polygons of model A and model B are matched per image (IoU >= 0.5).  Fused score = mean of the two confidences (an unmatched prediction counts the
other model's confidence as 0), so panels both models agree on rank first.  Two outputs:
  union   every hotspot of either model
  topN    the N best fused scores (default N = 1700, the #25 count)
Panels: A's solar_panel polygons; a panel that becomes a hotspot (from B only) is removed from the panel list, and an A hotspot that is not kept is
written back as a solar_panel, so every physical panel appears exactly once.

    python scripts/analysis/fuse_hotspots.py --a IR_f1_640_transplantv6a_flipud --b IR_f1_640_v9geo_ep32 --tag v6a_v9ep32 --n 1700
"""
import argparse
import json
import subprocess
import sys

import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline")
from consistency_filter import detect  # noqa: E402

BASE = "outputs/submissions/uploaded/final_official_A_gray_c0.1.json"


def iou(p, q):
    return p.intersection(q).area / max(p.union(q).area, 1e-9)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--n", type=int, default=1700); ap.add_argument("--device", default="0"); a = ap.parse_args()
    base = json.load(open(BASE)); keys = sorted(k for k in base if "/IR/" in k); grey = [f"data/processed/test_ir_gray/{k}" for k in keys]; cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    reason = next(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot")
    dA = detect(YOLO(f"outputs/checkpoints/{a.a}/weights/best.pt"), grey, 0.1, a.device); dB = detect(YOLO(f"outputs/checkpoints/{a.b}/weights/best.pt"), grey, 0.1, a.device)
    cand = []; panels = {}; nA = nB = both = 0
    for k, ra, rb in zip(keys, dA, dB):
        panels[k] = [o for o in ra if o["label"] != "hotspot" and o["conf"] >= 0.5]
        ha = [o for o in ra if o["label"] == "hotspot"]; hb = [o for o in rb if o["label"] == "hotspot"]; nA += len(ha); nB += len(hb)
        PA = [Polygon(o["points"]).buffer(0) for o in ha]; PB = [Polygon(o["points"]).buffer(0) for o in hb]; used = set()
        for i, o in enumerate(ha):
            j = max(range(len(hb)), key=lambda j: iou(PA[i], PB[j]), default=None)
            if j is not None and j not in used and iou(PA[i], PB[j]) >= 0.5: used.add(j); both += 1; cand.append(((o["conf"] + hb[j]["conf"]) / 2, k, o["points"], "A"))
            else: cand.append((o["conf"] / 2, k, o["points"], "A"))
        for j, o in enumerate(hb):
            if j not in used: cand.append((o["conf"] / 2, k, o["points"], "B"))
    print(f"A {nA} hotspots, B {nB}, matched {both}, union {len(cand)}")
    for name, sel in (("union", cand), (f"top{a.n}", sorted(cand, key=lambda t: -t[0])[:a.n])):
        out = {k: v for k, v in base.items() if "/IR/" not in k}; chosen = {}
        for s, k, pts, src in sel: chosen.setdefault(k, []).append((pts, src))
        for k in keys:
            hot = chosen.get(k, []); HP = [Polygon(p).buffer(0) for p, _ in hot]
            keep_p = [o for o in panels[k] if not any(iou(Polygon(o["points"]).buffer(0), h) >= 0.5 for h in HP)]
            back = [pts for s, kk, pts, src in cand if kk == k and src == "A" and not any(iou(Polygon(pts).buffer(0), h) >= 0.5 for h in HP)]  # dropped A hotspots -> panels
            out[k] = [{"label": "solar_panel", "points": o["points"]} for o in keep_p] + [{"label": "solar_panel", "points": p} for p in back] + [{"label": "hotspot", "points": p, "reason": reason} for p, _ in hot]
        nh = sum(len(v) for v in chosen.values()); nc = sum(len(v) for k, v in chosen.items() if k in cols)
        src = f"outputs/predictions/det_fuse_{a.tag}_{name}.json"; cnd = f"outputs/submissions/candidates/final_official_fuse_{a.tag}_{name}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
        rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cnd], capture_output=True).returncode
        srcs = [src_ for v in chosen.values() for _, src_ in v]
        print(f"{name}: {nh} hotspots (false-colour {nc}, grey {nh - nc}); from A {srcs.count('A')} (incl. matched), B-only {srcs.count('B')}; official check exit {rc}; {cnd}")


if __name__ == "__main__":
    main()
