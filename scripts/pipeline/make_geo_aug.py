"""v9: geometric (+ light photometric) augmentation of an existing YOLO-seg IR dataset, aimed at the false-colour test domain.

Evidence (same filters, all panels): the 200 false-colour test images are dense arrays of PORTRAIT panels of ~45 px (sqrt area), 88 per image; train has
dense scenes of LANDSCAPE panels (~29 px, 92 % landscape) and close-ups of mostly portrait panels (~154 px, 9 per image) - the combination never occurs.

Output dataset = every base train image (kept, a share rotated by 90/270 degrees) + extra n x n mosaics of base images (2x2 and 3x3; tiles shrunk to 1/n,
labels transformed) ; a share of all outputs goes through the false-colour round trip (stretch, INFERNO, JPEG, inverse LUT).  Val = the base val (symlinks).
Rotation is drawn per image: dense scenes (>= 60 instances, landscape panels) with --p-rot-dense, others with --p-rot-other, so that dense arrays of portrait
panels appear.  Photometric round trip with --p-photo.  Instances smaller than --min-area px^2 after shrinking are dropped.

    python scripts/pipeline/make_geo_aug.py --base IR_fold1_transplant_v6a --name IR_fold1_transplant_v9geo
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "scripts/analysis")
from fc_sim_stress import simulate  # noqa: E402


def read_labels(p):
    out = []
    for l in Path(p).read_text().split("\n"):
        v = l.split()
        if len(v) >= 7: out.append((int(v[0]), np.array(v[1:], np.float32).reshape(-1, 2)))
    return out


def write_labels(p, labs):
    Path(p).write_text("".join(f"{c} " + " ".join(f"{x:.6f}" for x in np.clip(xy, 0, 1).ravel()) + "\n" for c, xy in labs))


def rotate(img, labs, k):
    """k = 1: 90 degrees clockwise, k = 3: 270 degrees clockwise (normalised coordinates)."""
    if k == 1: return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE), [(c, np.stack([1 - xy[:, 1], xy[:, 0]], 1)) for c, xy in labs]
    return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE), [(c, np.stack([xy[:, 1], 1 - xy[:, 0]], 1)) for c, xy in labs]


def area_px(xy, w, h):
    return abs(cv2.contourArea((xy * [w, h]).astype(np.float32)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--name", required=True); ap.add_argument("--out-root", default="data/processed/yolo")
    ap.add_argument("--n2", type=float, default=0.5, help="number of 2x2 mosaics as a fraction of the base train images (0.5 -> base 60 %% / 2x2 30 %%)")
    ap.add_argument("--n3", type=float, default=1 / 6, help="number of 3x3 mosaics as a fraction of the base train images (1/6 -> 10 %% of the output)")
    ap.add_argument("--p-rot-dense", type=float, default=0.6); ap.add_argument("--p-rot-other", type=float, default=0.15); ap.add_argument("--p-photo", type=float, default=0.15)
    ap.add_argument("--min-area", type=float, default=20.0); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    rng = np.random.default_rng(a.seed); base = Path(a.out_root).resolve() / a.base; out = Path(a.out_root).resolve() / a.name
    for sub in ("images/train", "images/val", "labels/train", "labels/val"): (out / sub).mkdir(parents=True, exist_ok=True)
    for kind in ("images", "labels"):
        for p in (base / kind / "val").iterdir():
            q = out / kind / "val" / p.name
            if not (q.is_symlink() or q.exists()): os.symlink(os.path.realpath(p), q)
    imgs = sorted((base / "images" / "train").iterdir()); items = [(p, base / "labels" / "train" / f"{p.stem}.txt") for p in imgs]
    st = {"kept": 0, "rotated": 0, "photo": 0, "mosaic2": 0, "mosaic3": 0, "dropped_small": 0}

    def finish(img, labs, dense, stem):
        if rng.random() < (a.p_rot_dense if dense else a.p_rot_other): img, labs = rotate(img, labs, 1 if rng.random() < 0.5 else 3); st["rotated"] += 1
        if rng.random() < a.p_photo: img = simulate(img, float(rng.uniform(0, 1)), int(rng.integers(90, 98))); st["photo"] += 1
        h, w = img.shape[:2]; keep = [(c, xy) for c, xy in labs if area_px(xy, w, h) >= a.min_area]; st["dropped_small"] += len(labs) - len(keep)
        cv2.imwrite(str(out / "images" / "train" / f"{stem}.png"), img); write_labels(out / "labels" / "train" / f"{stem}.txt", keep)

    for p, lp in items:
        labs = read_labels(lp); finish(cv2.imread(str(p), 0), labs, len(labs) >= 60, f"g_{p.stem}"); st["kept"] += 1
    for n, frac in ((2, a.n2), (3, a.n3)):
        for m in range(int(round(frac * len(items)))):
            H, W = 512, 640; h, w = H // n, W // n; frame = np.zeros((H, W), np.uint8); labs = []
            for t, j in enumerate(rng.choice(len(items), n * n, replace=False)):
                g = cv2.imread(str(items[j][0]), 0); oy, ox = (t // n) * h, (t % n) * w; frame[oy:oy + h, ox:ox + w] = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
                labs += [(c, (xy * [w, h] + [ox, oy]) / [W, H]) for c, xy in read_labels(items[j][1])]
            finish(frame, labs, len(labs) >= 60, f"m{n}_{m:05d}"); st[f"mosaic{n}"] += 1
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: hotspot\n")
    print(f"{a.name}: {st} -> {out}/data.yaml")


if __name__ == "__main__":
    main()
