"""Label-based generalisation check on the external PV-HSD-2025 valid set (DJI false-colour thermal, tiny hot-cell boxes).

The images are converted to grey with a palette estimated from the data (pvhsd_convert), run through the same IR pipeline as the test set
(panel conf 0.5, hotspot conf 0.1) and scored at PANEL level: GT hot panel = any predicted panel (solar_panel or hotspot) that contains the centre of a GT box;
predicted hot panel = polygon labelled hotspot.  Precision / recall / F1 over panels (no IoU: panels come from our own model).  Boxes are tiny local hot cells while the
contest labels whole panels, so absolute numbers are NOT comparable with the leaderboard; the question is whether the RANKING of models agrees with it.

    python scripts/analysis/pvhsd_eval.py --models IR_f1_640_scale065=A IR_f1_640_transplantv6a_flipud=v6a_ep35 --device 1
"""
import argparse
import glob
import os
import sys

import numpy as np
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline")
from consistency_filter import detect  # noqa: E402

D = "data/external/PV-HSD-2025/dataset/valid"; G = "data/cache/pvhsd/valid_gray"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--device", default="1"); ap.add_argument("--hot-conf", type=float, default=0.1); a = ap.parse_args()
    ids = sorted(os.path.basename(f).rsplit(".", 1)[0] for f in glob.glob(f"{G}/*.png")); paths = [f"{G}/{i}.png" for i in ids]; gt = {}
    for i in ids:
        L = [l.split() for l in open(f"{D}/labels/{i}.txt").read().split("\n") if l.strip()]; gt[i] = [(float(x) * 640, float(y) * 512) for _, x, y, _, _ in L]
    n_box = sum(len(v) for v in gt.values()); print(f"{len(ids)} images, {n_box} GT boxes, {sum(bool(v) for v in gt.values())} images with a box")
    print(f"{'model':16s} {'pred hot':>8s} {'GT hot':>7s} {'TP':>6s} {'P':>6s} {'R':>6s} {'F1':>6s} | box recall (centre in a predicted hotspot)")
    for spec in a.models:
        ck, lab = spec.split("="); dets = detect(YOLO(f"outputs/checkpoints/{ck}/weights/best.pt"), paths, a.hot_conf, a.device); tp = ph = gh = bh = 0
        for i, objs in zip(ids, dets):
            P = [(Polygon(o["points"]).buffer(0), o["label"]) for o in objs if o["label"] == "hotspot" or o["conf"] >= 0.5]; pts = [Point(x, y) for x, y in gt[i]]
            hot_gt = {j for j, (poly, _) in enumerate(P) if any(poly.contains(p) for p in pts)}; hot_pr = {j for j, (_, l) in enumerate(P) if l == "hotspot"}
            tp += len(hot_gt & hot_pr); ph += len(hot_pr); gh += len(hot_gt); bh += sum(any(poly.contains(p) for j, (poly, l) in enumerate(P) if l == "hotspot") for p in pts)
        p = tp / max(ph, 1); r = tp / max(gh, 1); print(f"{lab:16s} {ph:8d} {gh:7d} {tp:6d} {p:6.3f} {r:6.3f} {2 * p * r / max(p + r, 1e-9):6.3f} | {bh / max(n_box, 1):.3f}", flush=True)


if __name__ == "__main__":
    main()
