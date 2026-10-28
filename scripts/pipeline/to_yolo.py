"""Convert one modality of the training set to an Ultralytics YOLO-seg dataset for one CV fold.

EO and IR are trained as separate models (different resolution, different defect class):
    EO: 0 solar_panel, 1 crack        IR: 0 solar_panel, 1 hotspot
Images are symlinked, labels are normalised polygons.

    python scripts/pipeline/to_yolo.py --modality EO --fold 0
"""
import argparse
import json
import os
from pathlib import Path

import zlib

import cv2
import numpy as np
from scipy.spatial import cKDTree

_LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32); _TREE = cKDTree(_LUT)

from pvdefect.datasets.labelme import DEFECT_OF, load_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--fold", type=int, default=0, help="validation fold; -1 = train on everything")
    ap.add_argument("--out-root", default="data/processed/yolo")
    ap.add_argument("--all-train", action="store_true", help="train on ALL images; fold-k images are also listed as val (monitoring only, leaky)")
    ap.add_argument("--colourize", action="store_true", help="IR only: add an INFERNO false-colour copy of every TRAIN image (same labels). Test IR has 28.7%% false-colour images, train 0%%")
    ap.add_argument("--colour-only", action="store_true", help="with --colourize: train ONLY on INFERNO images (every grey train image is replaced by its false-colour version, no grey copy)")
    ap.add_argument("--rt-aug", type=float, default=0.0, help="grey->(random p1-p99 stretch)->INFERNO->JPEG(80-95)->inverse LUT round trip applied to this share of TRAIN images (domain randomisation for the false-colour test images)")
    ap.add_argument("--clahe", type=float, default=0.0, help="apply CLAHE (this clip limit, 8x8 tiles, black background kept) to EVERY train and val image")
    ap.add_argument("--three-channel", action="store_true", help="write every train/val image as the 3-channel representation of ir_channels.py")
    ap.add_argument("--oversample-hotspot", type=int, default=0, help="IR: add K extra copies of every TRAIN image that contains a hotspot (class-imbalance test)")
    a = ap.parse_args()

    names = ["solar_panel", DEFECT_OF[a.modality]]
    cls_id = {n: i for i, n in enumerate(names)}
    sp = json.loads(Path(a.splits).read_text())
    fold_of = dict(zip(sp["ids"], sp["fold"]))

    out = Path(a.out_root).resolve() / (f"{a.modality}_all" if a.all_train else f"{a.modality}_fold{a.fold}") if not a.colourize else Path(a.out_root).resolve() / (f"{a.modality}_all_colour" if a.all_train else f"{a.modality}_fold{a.fold}_colour{'only' if a.colour_only else ''}")
    if a.oversample_hotspot: out = out.parent / f"{out.name}_hsx{a.oversample_hotspot}"
    if a.rt_aug: out = out.parent / f"{out.name}_rtaug"
    if a.clahe: out = out.parent / f"{out.name}_clahe"
    if a.three_channel: out = out.parent / f"{out.name}_3ch"
    counts = {"train": 0, "val": 0}
    for s in load_train(a.train_root, a.modality):
        splits = ["train"] + (["val"] if fold_of[s.sample_id] == a.fold else []) if a.all_train else ["val" if fold_of[s.sample_id] == a.fold else "train"]
        for split in splits:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            link = out / "images" / split / s.image_path.name
            if link.is_symlink() or link.exists():
                link.unlink()
            if a.colour_only and a.colourize and split == "train": pass  # replaced below by the coloured file with the same name
            elif a.colour_only and a.colourize and split == "val":  # validate on colour images too
                g0 = cv2.imread(str(s.image_path), 0); c0 = cv2.applyColorMap(g0, cv2.COLORMAP_INFERNO); c0[g0 <= 5] = 0; cv2.imwrite(str(link), c0, [cv2.IMWRITE_JPEG_QUALITY, 95])
            elif a.rt_aug and split == "train" and (zlib.crc32(s.sample_id.encode()) % 1000) / 1000 < a.rt_aug:
                r = np.random.default_rng(zlib.crc32(s.sample_id.encode())); g0 = cv2.imread(str(s.image_path), 0)
                if r.random() < 0.5:
                    nz = g0[g0 > 5]; lo, hi = (np.percentile(nz, 1), np.percentile(nz, 99)) if nz.size else (0, 255)
                    g1 = np.where(g0 > 5, np.clip((g0.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255), 0).astype(np.uint8)
                else: g1 = g0
                col = cv2.applyColorMap(g1, cv2.COLORMAP_INFERNO); col[g0 <= 5] = 0; col = cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, int(r.integers(80, 96))])[1], 1)
                _, idx = _TREE.query(col.reshape(-1, 3).astype(np.float32)); gi = idx.reshape(g0.shape).astype(np.uint8); gi[col.sum(2) < 30] = 0; cv2.imwrite(str(link), gi, [cv2.IMWRITE_JPEG_QUALITY, 95])
            elif a.three_channel:
                from ir_channels import three_channel
                cv2.imwrite(str(link), three_channel(cv2.imread(str(s.image_path), 0)), [cv2.IMWRITE_JPEG_QUALITY, 95])
            elif a.clahe:
                g0 = cv2.imread(str(s.image_path), 0); c0 = cv2.createCLAHE(clipLimit=a.clahe, tileGridSize=(8, 8)).apply(g0); c0[g0 <= 5] = 0; cv2.imwrite(str(link), c0, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else: os.symlink(s.image_path.resolve(), link)

        if a.oversample_hotspot and "train" in splits and any(sh.label == "hotspot" for sh in s.shapes):
            for j in range(1, a.oversample_hotspot + 1):
                link = out / "images" / "train" / f"{s.image_path.stem}_dup{j}{s.image_path.suffix}"
                if link.is_symlink() or link.exists(): link.unlink()
                os.symlink(s.image_path.resolve(), link); counts["train"] += 1
                (out / "labels" / "train" / f"{s.image_path.stem}_dup{j}.txt").write_text("\n".join(f"{cls_id[sh.label]} " + " ".join(f"{v:.6f}" for v in np.clip(sh.points / [s.width, s.height], 0, 1).ravel()) for sh in s.shapes) + "\n")
        if a.colourize and "train" in splits:  # false-colour twin: grey intensity -> INFERNO; half of them auto-stretched (p1-p99), as camera displays do
            g = cv2.imread(str(s.image_path), 0); r = np.random.default_rng(abs(hash(s.sample_id)) % 2**32)
            if r.random() < 0.5:
                nz = g[g > 5]; lo, hi = (np.percentile(nz, 1), np.percentile(nz, 99)) if nz.size else (0, 255)
                g2 = np.where(g > 5, np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255), 0).astype(np.uint8)
            else:
                g2 = g
            cimg = cv2.applyColorMap(g2, cv2.COLORMAP_INFERNO); cimg[g <= 5] = 0
            cpath = out / "images" / "train" / (s.image_path.name if a.colour_only else f"{s.sample_id}_inferno.jpg"); cv2.imwrite(str(cpath), cimg, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines = []
        for sh in s.shapes:
            if sh.label not in cls_id:
                raise ValueError(f"{s.sample_id} {a.modality}: unexpected label {sh.label}")
            p = np.clip(sh.points / [s.width, s.height], 0, 1)
            lines.append(f"{cls_id[sh.label]} " + " ".join(f"{v:.6f}" for v in p.ravel()))
        for split in splits:
            (out / "labels" / split / f"{s.sample_id}.txt").write_text("\n".join(lines) + "\n")
            counts[split] += 1
        if a.colourize and "train" in splits:
            if not a.colour_only: (out / "labels" / "train" / f"{s.sample_id}_inferno.txt").write_text("\n".join(lines) + "\n"); counts["train"] += 1

    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    )
    print(f"{a.modality} fold {a.fold}: {counts} -> {out}/data.yaml")


if __name__ == "__main__":
    main()
