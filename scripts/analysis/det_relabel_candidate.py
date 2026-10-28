"""Candidate submissions from a DETECTION model: every predicted hotspot / hot-spot box is mapped to a panel polygon of the base submission (#25) and the N panels with the
highest box confidence become hotspots; all other polygons are solar_panel.  Panel geometry never changes, so only the hotspot decision differs from #25.

Mapping: a box votes for the panel containing its centre (nearest panel centre when it falls in a gap); a panel's score = max confidence of its boxes (--agg max) or the sum (--agg sum).
Classes: --classes hotspot  uses class 1 of a 2-class panel-box model ('hotspot'); --classes all  uses every class (the 1-class spot model).

    python scripts/analysis/det_relabel_candidate.py --run IR_f1_640_detpanel_flipud --weights epoch30 --classes hotspot --n 746 1700 --device 0
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

BASE = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--weights", default="last", help="epochNN | last | best"); ap.add_argument("--classes", choices=["hotspot", "all"], default="all")
    ap.add_argument("--n", type=int, nargs="+", default=[746, 1700]); ap.add_argument("--agg", choices=["max", "sum"], default="max"); ap.add_argument("--conf", type=float, default=0.02); ap.add_argument("--device", default="0"); ap.add_argument("--tag", default=None); a = ap.parse_args()
    sub = json.load(open(BASE)); keys = sorted(k for k in sub if "/IR/" in k); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot")
    m = YOLO(f"outputs/checkpoints/{a.run}/weights/{a.weights}.pt"); score = {}; nbox = 0
    def results():
        for b in range(0, len(keys), 8):  # explicit chunks: one predict() call per 8 images keeps GPU memory flat
            for k, r in zip(keys[b:b + 8], m.predict([f"data/processed/test_ir_gray/{k}" for k in keys[b:b + 8]], conf=a.conf, imgsz=640, device=a.device, verbose=False)): yield k, r
    for k, r in results():
        P = [Polygon(o["points"]).buffer(0) if len(o["points"]) >= 3 else None for o in sub[k]]; cen = np.array([p.centroid.coords[0] if p is not None and not p.is_empty else (1e9, 1e9) for p in P])
        if r.boxes is None or not len(r.boxes): continue
        for (x0, y0, x1, y1), c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            if a.classes == "hotspot" and int(c) != 1: continue
            nbox += 1; pt = Point((x0 + x1) / 2, (y0 + y1) / 2); hit = [j for j, p in enumerate(P) if p is not None and not p.is_empty and p.contains(pt)]
            j = hit[0] if hit else int(np.argmin(np.linalg.norm(cen - [pt.x, pt.y], axis=1)))
            if not hit and np.linalg.norm(cen[j] - [pt.x, pt.y]) > 40: continue
            score[(k, j)] = max(score.get((k, j), 0.0), float(cf)) if a.agg == "max" else score.get((k, j), 0.0) + float(cf)
    ranked = sorted(score.items(), key=lambda t: -t[1]); tag = a.tag or f"{a.run}_{a.weights}_{a.classes}"; print(f"{tag}: {nbox} boxes -> {len(ranked)} distinct panels with a score; scores >=0.5: {sum(v >= 0.5 for _, v in ranked)}")
    base_h = {(k, j) for k in keys for j, o in enumerate(sub[k]) if o["label"] == "hotspot"}
    for n in a.n:
        chosen = {kj for kj, _ in ranked[:n]}; out = {k: v for k, v in sub.items() if "/IR/" not in k}
        for k in keys: out[k] = [{"label": "hotspot", "points": o["points"], "reason": reason} if (k, j) in chosen else {"label": "solar_panel", "points": o["points"]} for j, o in enumerate(sub[k])]
        src = f"outputs/predictions/det_{tag}_top{n}.json"; cand = f"outputs/submissions/candidates/final_official_{tag}_top{n}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
        rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode; nc = sum(k in cols for k, _ in chosen)
        print(f"  top{n}: {len(chosen)} hotspots (false-colour {nc}, grey {len(chosen) - nc}); shared with #25 {len(chosen & base_h)}; min score {ranked[min(n, len(ranked)) - 1][1]:.3f}; official check exit {rc}; {cand}")


if __name__ == "__main__":
    main()
