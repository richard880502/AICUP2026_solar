"""Add real PV-HSD-2025 thermal images (grey from the raw 16-bit payload, see pvhsd_extract.py) to a YOLO-seg dataset of ours.

PV-HSD labels are tiny boxes around hot cells; our labels are whole-panel polygons.  Panels are therefore taken from our own IR model (panel conf >= 0.5,
plus hotspot-labelled polygons, de-duplicated) and every panel that contains the centre of at least one GT box becomes class hotspot, all other panels solar_panel.
Images with a GT box that falls on no detected panel are skipped (we do not know what is there).  At most --per-scene frames per scene id (the file name prefix) are kept,
because consecutive frames of one scene are near-duplicates.

    python scripts/pipeline/make_pvhsd_dataset.py --base IR_fold1_transplant_v6a --name IR_fold1_transplant_v8pv --n 1500
"""
import argparse
import glob
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline")
from consistency_filter import detect  # noqa: E402

ROOT = "data/external/PV-HSD-2025/dataset"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True, help="existing dataset folder name under data/processed/yolo"); ap.add_argument("--name", required=True, help="output dataset folder name")
    ap.add_argument("--n", type=int, default=1500); ap.add_argument("--per-scene", type=int, default=2); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--split", default="train")
    ap.add_argument("--weights", default="outputs/checkpoints/IR_f1_640_transplantv6a_flipud/weights/best.pt"); ap.add_argument("--device", default="1"); ap.add_argument("--out-root", default="data/processed/yolo"); a = ap.parse_args()
    grey = sorted(glob.glob(f"data/cache/pvhsd/{a.split}_gray/*.png")); rng = random.Random(a.seed); by = {}
    for f in grey: by.setdefault(Path(f).stem.rsplit("_", 1)[0], []).append(f)
    cand = []
    for k in sorted(by): rng.shuffle(by[k]); cand += by[k][:a.per_scene]
    rng.shuffle(cand); cand = cand[:int(a.n * 1.4)]; print(f"{len(grey)} grey images, {len(by)} scenes, {len(cand)} candidates after the per-scene cap", flush=True)
    dets = detect(YOLO(a.weights), cand, 0.1, a.device)
    base = Path(a.out_root).resolve() / a.base; out = Path(a.out_root).resolve() / a.name
    for sub in ("images/train", "images/val", "labels/train", "labels/val"): (out / sub).mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):  # everything of the base dataset (symlinks to the same files)
        for kind in ("images", "labels"):
            for p in (base / kind / split).iterdir():
                q = out / kind / split / p.name
                if q.is_symlink() or q.exists(): q.unlink()
                os.symlink(os.path.realpath(p), q)
    kept = skipped = n_hot = n_pan = 0
    for f, objs in zip(cand, dets):
        if kept >= a.n: break
        stem = Path(f).stem; L = [l.split() for l in open(f"{ROOT}/{a.split}/labels/{stem}.txt").read().split("\n") if l.strip()]; pts = [Point(float(x) * 640, float(y) * 512) for _, x, y, _, _ in L]
        polys = sorted(((Polygon(o["points"]).buffer(0), o["conf"]) for o in objs if o["label"] == "hotspot" or o["conf"] >= 0.5), key=lambda t: -t[1]); P = []
        for poly, _ in polys:
            if poly.is_empty: continue
            if poly.geom_type != "Polygon": poly = max(poly.geoms, key=lambda g: g.area)
            if poly.area < 150: continue
            if not any(poly.intersection(q).area / max(poly.union(q).area, 1e-9) > 0.5 for q in P): P.append(poly)
        if not pts or len(P) < 2: skipped += 1; continue
        hot = set(); ok = True
        for p in pts:
            hit = [j for j, q in enumerate(P) if q.distance(p) <= 3.0]
            if not hit: ok = False; break
            hot.add(min(hit, key=lambda j: P[j].distance(p) + 1e-3 * P[j].area))
        if not ok: skipped += 1; continue
        lines = []
        for j, q in enumerate(P):
            qs = q.simplify(1.0); qs = qs if qs.geom_type == "Polygon" else max(qs.geoms, key=lambda g: g.area); xy = np.asarray(qs.exterior.coords)[:-1] / [640, 512]
            if len(xy) < 3: continue
            lines.append(f"{1 if j in hot else 0} " + " ".join(f"{v:.6f}" for v in np.clip(xy, 0, 1).ravel()))
        cv2.imwrite(str(out / "images" / "train" / f"pv_{stem}.png"), cv2.imread(f, 0)); (out / "labels" / "train" / f"pv_{stem}.txt").write_text("\n".join(lines) + "\n"); kept += 1; n_hot += len(hot); n_pan += len(P)
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: hotspot\n")
    print(f"kept {kept} PV-HSD images ({n_hot} hotspot panels of {n_pan} panels), skipped {skipped} -> {out}/data.yaml")


if __name__ == "__main__":
    main()
