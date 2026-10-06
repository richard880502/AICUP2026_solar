"""Evaluate a trained YOLO-seg model on a validation fold with the PROXY metric.

Predicts once at a very low confidence, then sweeps confidence threshold x polygon shape
mode offline, because the submission has no confidence field (every object counts toward
precision) and so the cut-off is a tunable part of the system.

    python scripts/pipeline/eval_yolo.py --weights outputs/checkpoints/<run>/weights/best.pt --modality IR --fold 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from pvdefect.datasets.labelme import load_train
from pvdefect.evaluation.proxy_metric import score
from pvdefect.inference.polygon import fit_quad, simplify
from pvdefect.inference.yolo_predict import predict_chunked

SHAPES = {"raw": lambda p: p, "simp0.02": lambda p: simplify(p, 0.02), "quad": fit_quad}


def key_of(s):
    return f"train/{s.modality}/image/{s.image_path.name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=4, help="inference batch; keep small, the GPU is shared")
    ap.add_argument("--confs", type=float, nargs="+", default=[0.1, 0.25, 0.4, 0.5, 0.6, 0.75])
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", default=None, help="optional json dump of the grid")
    a = ap.parse_args()

    sp = json.loads(Path(a.splits).read_text())
    fold_of = dict(zip(sp["ids"], sp["fold"]))
    val = [s for s in load_train(a.train_root, a.modality) if fold_of[s.sample_id] == a.fold]
    gt = {key_of(s): [{"label": sh.label, "points": sh.points.tolist()} for sh in s.shapes] for s in val}

    model = YOLO(a.weights)
    names = model.names
    imgsz = a.imgsz or (960 if a.modality == "EO" else 640)  # must match the training imgsz
    raw = {}  # key -> list of (label, polygon, conf)
    for s, r in zip(val, predict_chunked(model, [str(s.image_path) for s in val], conf=0.001, imgsz=imgsz,
                                         batch=a.batch, device=a.device, retina_masks=True)):
        objs = []
        if r.masks is not None:
            for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if len(xy) >= 3:
                    objs.append((names[int(c)], np.asarray(xy, np.float32), float(cf)))
        raw[key_of(s)] = objs

    grid = {}
    print(f"{a.modality} fold {a.fold}: {len(val)} val images, proxy IoU>={a.iou}\n")
    print(f"{'shape':9s} {'conf':>5s} | " + " | ".join(f"{c[:10]:>10s} P/R/F1" for c in names.values()) + " | macroF1")
    for shape, fn in SHAPES.items():
        for conf in a.confs:
            pred = {k: [{"label": l, "points": fn(p).tolist()} for l, p, cf in v if cf >= conf] for k, v in raw.items()}
            res = score(pred, gt, iou_thr=a.iou, classes=tuple(names.values()))
            grid[f"{shape}@{conf}"] = res
            cols = " | ".join(
                f"{res['per_class'][c]['precision']:.2f}/{res['per_class'][c]['recall']:.2f}/{res['per_class'][c]['f1']:.2f}".rjust(21)
                for c in names.values()
            )
            print(f"{shape:9s} {conf:5.2f} | {cols} | {res['macro_f1']:.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps(grid, indent=1))


if __name__ == "__main__":
    main()
