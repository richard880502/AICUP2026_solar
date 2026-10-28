"""Peer-relative augmentation: teach the detector that "brighter than the whole image" is NOT "brighter than the neighbours".

Dominant false-positive mode of the transplant models on the false-colour test images: a whole COLUMN (or row, or one side of an array) of panels is warmer than the rest of the image and every panel in it gets
framed, although each is exactly as warm as its neighbours in the same column.  Train never contains that situation (its hotspots are single panels warmer than their neighbours), so the model never had to learn
the real definition.  Here, for dense scenes (>= --min-panels labelled panels), an EXTRA copy of the image is written in which
  * 1-3 whole columns (>= 3 panels each) get a common additive grey offset U(15, 45) (70 % warm / 30 % cold), feathered at the panel borders,
  * with probability --p-row the same for 1-2 rows,
  * with probability --p-ramp a smooth array-wide ramp (horizontal or vertical, +-U(10, 35)) over the non-black pixels.
Labels are copied UNCHANGED (hotspot panels stay hotspots, normal panels stay normal): only a panel that is warmer than its column neighbours can be a hotspot.  Single panels are never offset on their own.
No test data, no test labels.

    python scripts/pipeline/make_peer_aug.py --base IR_fold1_transplant_v6a --name IR_fold1_transplant_v10peer
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np


def read(p):
    out = []
    for l in Path(p).read_text().split("\n"):
        v = l.split()
        if len(v) >= 7: out.append((int(v[0]), np.array(v[1:], np.float32).reshape(-1, 2)))
    return out


def groups(centres, widths, axis, gap_factor=0.6):
    """cluster panels into columns (axis 0 = x) or rows (axis 1 = y) by gaps larger than gap_factor x the median panel size."""
    order = np.argsort(centres[:, axis]); gap = gap_factor * np.median(widths); out = [[order[0]]]
    for a, b in zip(order[:-1], order[1:]):
        if centres[b, axis] - centres[a, axis] > gap: out.append([])
        out[-1].append(b)
    return [g for g in out if len(g) >= 3]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out-root", default="data/processed/yolo"); ap.add_argument("--min-panels", type=int, default=30)
    ap.add_argument("--p-aug", type=float, default=1.0, help="share of dense images that get an extra augmented copy"); ap.add_argument("--p-row", type=float, default=0.3); ap.add_argument("--p-ramp", type=float, default=0.4); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    rng = np.random.default_rng(a.seed); base = Path(a.out_root).resolve() / a.base; out = Path(a.out_root).resolve() / a.name; st = {"images": 0, "cols": 0, "rows": 0, "ramps": 0}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True); (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for kind in ("images", "labels"):
            for p in (base / kind / split).iterdir():
                q = out / kind / split / p.name
                if not (q.is_symlink() or q.exists()): os.symlink(os.path.realpath(p), q)
    for p in sorted((base / "images" / "train").iterdir()):
        labs = read(base / "labels" / "train" / f"{p.stem}.txt")
        if len(labs) < a.min_panels or rng.random() > a.p_aug: continue
        g = cv2.imread(str(p), 0); h, w = g.shape; polys = [(pts * [w, h]).astype(np.int32) for _, pts in labs]; cen = np.array([pp.mean(0) for pp in polys]); size = np.array([np.sqrt(max(cv2.contourArea(pp.astype(np.float32)), 1)) for pp in polys])
        delta = np.zeros((h, w), np.float32); did = False
        for axis, name, n_max, prob in ((0, "cols", 3, 1.0), (1, "rows", 2, a.p_row)):
            if rng.random() > prob: continue
            gs = groups(cen, size, axis)
            if not gs: continue
            for gi in rng.choice(len(gs), min(int(rng.integers(1, n_max + 1)), len(gs)), replace=False):
                m = np.zeros((h, w), np.uint8)
                for i in gs[gi]: cv2.fillPoly(m, [polys[i]], 1)
                d = rng.uniform(15, 45) * (1 if rng.random() < 0.7 else -1); delta += cv2.GaussianBlur(m.astype(np.float32), (0, 0), 2.0) * d; st[name] += 1; did = True
        if rng.random() < a.p_ramp:
            amp = rng.uniform(10, 35) * rng.choice([-1, 1]); ys, xs = np.mgrid[0:h, 0:w].astype(np.float32); t = (xs / w if rng.random() < 0.5 else ys / h) - 0.5; delta += amp * 2 * t; st["ramps"] += 1; did = True
        if not did: continue
        img = np.where(g > 5, np.clip(g.astype(np.float32) + delta, 6, 255), g).astype(np.uint8); cv2.imwrite(str(out / "images" / "train" / f"peer_{p.stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / "train" / f"peer_{p.stem}.txt").write_text((base / "labels" / "train" / f"{p.stem}.txt").read_text()); st["images"] += 1
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: hotspot\n")
    print(f"{a.name}: +{st['images']} augmented copies (column offsets {st['cols']}, row offsets {st['rows']}, ramps {st['ramps']}) -> {out}/data.yaml")


if __name__ == "__main__":
    main()
