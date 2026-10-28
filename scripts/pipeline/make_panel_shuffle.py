"""Panel-shuffle augmentation: freely re-arrange the panels inside one image so a hotspot can appear at any position.

Train hotspots are a handful of physical panels that always sit at the same place (all 181 dense-scene hotspots are the same
bottom-row panel), so the detector learned "bottom row = hotspot".  Panel polygons are accurate, so every panel can be treated as a
tile: inside one image the contents of all panels are randomly permuted among panels of similar aspect ratio (perspective warp,
no brightness change - same scene, same stretch), and the labels follow the contents.  Every panel is pasted, so paste seams carry
no label information.
The output YOLO-seg dataset = the plain train images of the fold split (symlinks) + K shuffled copies of every train image with
>= --min-panels panels that contains a hotspot (and the same number of shuffled hotspot-free images).

    python scripts/pipeline/make_panel_shuffle.py --fold 1 --copies 3
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from pvdefect.datasets.labelme import load_train
from panel_roi import quad_of


def aspect(q):
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2; h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return w / max(h, 1e-3)


def shuffle(gray, shapes, rng):
    """Returns (image, labels) with panel contents permuted inside aspect-ratio bins."""
    quads = [quad_of(s.points).astype(np.float32) for s in shapes]; bins = {}
    for i, q in enumerate(quads):
        r = aspect(q)
        if 0.1 < r < 10: bins.setdefault(int(np.round(np.log(r) / 0.3)), []).append(i)  # degenerate quads stay in place
    src_of = list(range(len(shapes)))
    for idx in bins.values():
        p = rng.permutation(len(idx))
        for a, b in zip(idx, p): src_of[a] = idx[b]
    out = gray.copy(); H, W = gray.shape
    for t, s in enumerate(src_of):
        if t == s: continue
        M = cv2.getPerspectiveTransform(quads[s], quads[t]); warped = cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_LINEAR)
        m = np.zeros((H, W), np.uint8); cv2.fillConvexPoly(m, np.round(quads[t]).astype(np.int32), 1); out[m.astype(bool)] = warped[m.astype(bool)]
    labels = [{"label": shapes[s].label, "points": shapes[t].points} for t, s in enumerate(src_of)]
    return out, labels


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--train-root", default="data/raw/9_16_train_set/train"); ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--fold", type=int, default=1); ap.add_argument("--copies", type=int, default=3); ap.add_argument("--min-panels", type=int, default=8)
    ap.add_argument("--jpeg", type=int, default=92); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out-root", default="data/processed/yolo")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"])); items = load_train(a.train_root, "IR")
    tr = [s for s in items if fold_of[s.sample_id] != a.fold]; va = [s for s in items if fold_of[s.sample_id] == a.fold]
    out = Path(a.out_root).resolve() / f"IR_fold{a.fold}_shuffle"; cid = {"solar_panel": 0, "hotspot": 1}
    for sub in ("images/train", "images/val", "labels/train", "labels/val"): (out / sub).mkdir(parents=True, exist_ok=True)

    def write_labels(path, shapes, W, H):
        path.write_text("\n".join(f"{cid[s['label']]} " + " ".join(f"{v:.6f}" for v in np.clip(np.asarray(s['points']) / [W, H], 0, 1).ravel()) for s in shapes) + "\n")
    for split, its in (("train", tr), ("val", va)):
        for s in its:
            link = out / "images" / split / s.image_path.name
            if link.is_symlink() or link.exists(): link.unlink()
            os.symlink(s.image_path.resolve(), link); write_labels(out / "labels" / split / f"{s.sample_id}.txt", [{"label": sh.label, "points": sh.points} for sh in s.shapes], s.width, s.height)
    ok = lambda s: [sh for sh in s.shapes if sh.label in cid and cv2.contourArea(np.asarray(sh.points, np.float32)) > 150]
    pos = [s for s in tr if len(ok(s)) >= a.min_panels and any(sh.label == "hotspot" for sh in s.shapes)]
    neg = [s for s in tr if len(ok(s)) >= a.min_panels and not any(sh.label == "hotspot" for sh in s.shapes)]
    neg = [neg[i] for i in rng.permutation(len(neg))[:len(pos)]]; n = 0; moved = []
    for s in pos + neg:
        g = cv2.imread(str(s.image_path), 0); shapes = ok(s)
        for c in range(a.copies if s in pos else 1):
            img, labels = shuffle(g, shapes, rng); name = f"sh_{s.sample_id}_{c}"
            cv2.imwrite(str(out / "images" / "train" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg]); write_labels(out / "labels" / "train" / f"{name}.txt", labels, s.width, s.height); n += 1
            for l in labels:
                if l["label"] == "hotspot":
                    cy = [np.mean(np.asarray(x["points"])[:, 1]) for x in labels]; moved.append((np.mean(np.asarray(l["points"])[:, 1]) - min(cy)) / max(max(cy) - min(cy), 1))
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: hotspot\n")
    print(f"train {len(tr)} | shuffled images {n} (from {len(pos)} hotspot images x {a.copies} + {len(neg)} hotspot-free) -> {out}/data.yaml")
    if moved: print("shuffled hotspot vertical position (0 top, 1 bottom) p10/50/90:", np.percentile(moved, [10, 50, 90]).round(2).tolist())


if __name__ == "__main__":
    main()
