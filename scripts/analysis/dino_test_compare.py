"""Label-free look at DINOv3 hotspot predictions on the test IR images, next to the other hotspot sources.

Sources (all IR hotspot polygons keyed `test/IR/image/test_NNN.jpg`):
  dino   outputs/experiments/dino_test_hotspots_<tag>.json (dino_seg.py --predict-test)
  yolo   outputs/submissions/candidates/final_official_IR_A.json (YOLO A recipe, conf 0.5)
  crack  outputs/submissions/candidates/final_official_crackmap_only.json (EO crack -> IR hotspot by layout matching)
Reports counts, images covered, size (sqrt area) vs the training hotspots, and pairwise overlap (IoU >= 0.5). None of it is a
score: only the leaderboard can say which source is right, so this is for choosing what to upload.

    python scripts/analysis/dino_test_compare.py --tag vitb_all --out outputs/experiments/dino_test_compare.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from pvdefect.datasets.labelme import load_train


def poly(p):
    g = Polygon(p)
    return g if g.is_valid else g.buffer(0)


def load_official(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: [a["points"] for a in v if a.get("label") == "hotspot"] for k, v in d.items() if "/IR/" in k}


def pairs(a, b, thr=0.5):
    """Greedy one-to-one matches between two {image: [points]} sources at IoU >= thr."""
    tp = 0
    for k in a:
        pa, pb = [poly(x) for x in a[k]], [poly(x) for x in b.get(k, [])]; used = set()
        for g in pa:
            best, bj = 0.0, None
            for j, h in enumerate(pb):
                if j in used or not g.intersects(h): continue
                iou = g.intersection(h).area / max(g.union(h).area, 1e-9)
                if iou > best: best, bj = iou, j
            if bj is not None and best >= thr: used.add(bj); tp += 1
    return tp


def stats(src):
    n = sum(len(v) for v in src.values()); imgs = sum(1 for v in src.values() if v)
    sz = [np.sqrt(poly(p).area) for v in src.values() for p in v]
    return {"polygons": n, "images_with_hotspot": imgs, "images": len(src), "sqrt_area_median": float(np.median(sz)) if sz else None,
            "sqrt_area_p10_p90": [float(np.percentile(sz, 10)), float(np.percentile(sz, 90))] if sz else None, "max_per_image": max((len(v) for v in src.values()), default=0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="vitb_all")
    ap.add_argument("--yolo", default="outputs/submissions/candidates/final_official_IR_A.json")
    ap.add_argument("--crack", default="outputs/submissions/candidates/final_official_crackmap_only.json")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dino = {k: [x["points"] for x in v] for k, v in json.loads(Path(f"outputs/experiments/dino_test_hotspots_{a.tag}.json").read_text()).items()}
    src = {"dino": dino, "yolo": load_official(a.yolo), "crack": load_official(a.crack)}
    train = [np.sqrt(poly(sh.points.tolist()).area) for s in load_train(a.train_root, "IR") for sh in s.shapes if sh.label == "hotspot"]
    out = {"train_hotspot_sqrt_area_median": float(np.median(train)), "sources": {k: stats(v) for k, v in src.items()}, "overlap_iou0.5": {}}
    for x in src:
        for y in src:
            if x != y: out["overlap_iou0.5"][f"{x}->{y}"] = pairs(src[x], src[y])
    for k, v in out["sources"].items(): print(k, v)
    print("train hotspot sqrt(area) median", round(out["train_hotspot_sqrt_area_median"], 1))
    for k, v in out["overlap_iou0.5"].items(): print(f"  matched {k}: {v}")
    if a.out: Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
