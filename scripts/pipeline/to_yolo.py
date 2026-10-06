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

import numpy as np

from pvdefect.datasets.labelme import DEFECT_OF, load_train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--fold", type=int, default=0, help="validation fold; -1 = train on everything")
    ap.add_argument("--out-root", default="data/processed/yolo")
    ap.add_argument("--all-train", action="store_true", help="train on ALL images; fold-k images are also listed as val (monitoring only, leaky)")
    a = ap.parse_args()

    names = ["solar_panel", DEFECT_OF[a.modality]]
    cls_id = {n: i for i, n in enumerate(names)}
    sp = json.loads(Path(a.splits).read_text())
    fold_of = dict(zip(sp["ids"], sp["fold"]))

    out = Path(a.out_root).resolve() / (f"{a.modality}_all" if a.all_train else f"{a.modality}_fold{a.fold}")
    counts = {"train": 0, "val": 0}
    for s in load_train(a.train_root, a.modality):
        splits = ["train"] + (["val"] if fold_of[s.sample_id] == a.fold else []) if a.all_train else ["val" if fold_of[s.sample_id] == a.fold else "train"]
        for split in splits:
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            link = out / "images" / split / s.image_path.name
            if link.is_symlink() or link.exists():
                link.unlink()
            os.symlink(s.image_path.resolve(), link)

        lines = []
        for sh in s.shapes:
            if sh.label not in cls_id:
                raise ValueError(f"{s.sample_id} {a.modality}: unexpected label {sh.label}")
            p = np.clip(sh.points / [s.width, s.height], 0, 1)
            lines.append(f"{cls_id[sh.label]} " + " ".join(f"{v:.6f}" for v in p.ravel()))
        for split in splits:
            (out / "labels" / split / f"{s.sample_id}.txt").write_text("\n".join(lines) + "\n")
            counts[split] += 1

    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    )
    print(f"{a.modality} fold {a.fold}: {counts} -> {out}/data.yaml")


if __name__ == "__main__":
    main()
