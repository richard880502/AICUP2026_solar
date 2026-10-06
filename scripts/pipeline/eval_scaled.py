"""Scale-shifted validation: simulate the test set's farther IR shots by shrinking validation images (and polygons).

Test IR panels are ~2x smaller than training ones (median sqrt-area 21 px vs 39 px; 44% under 20 px vs 20%). Each val image is
shrunk by `scale` and pasted at a random position on a black canvas of the original size; GT polygons are scaled and shifted
the same way. Reports proxy P/R/F1 per class at IoU 0.5 and 0.75 for each scale, with the same post-processing as predict_test
(per-class confidence, polygon NMS, approxPolyDP 2%).

    python scripts/pipeline/eval_scaled.py --weights outputs/checkpoints/yolo11s_IR_f1_640/weights/best.pt --modality IR --fold 1 --device 1
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pvdefect.datasets.labelme import load_train
from pvdefect.evaluation.proxy_metric import score
from pvdefect.inference.polygon import simplify
from pvdefect.inference.postprocess import polygon_nms
from pvdefect.inference.yolo_predict import predict_chunked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--modality", default="IR", choices=["EO", "IR"])
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.7, 0.5, 0.35])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tmp", default="data/cache/scaled_val")
    ap.add_argument("--out-json", default=None, help="write all per-scale / per-IoU / per-class metrics here")
    a = ap.parse_args()
    imgsz = a.imgsz or (960 if a.modality == "EO" else 640)
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    val = [s for s in load_train(a.train_root, a.modality) if fold_of[s.sample_id] == a.fold]
    model = YOLO(a.weights); names = model.names; rng = np.random.default_rng(0)
    print(f"{a.modality} fold {a.fold}: {len(val)} val images | conf {a.conf} | imgsz {imgsz}")
    results = {}
    for scale in a.scales:
        tmp = Path(a.tmp) / f"s{scale}"; tmp.mkdir(parents=True, exist_ok=True); gt, paths = {}, []
        for s in val:
            img = cv2.imread(str(s.image_path)); H, W = img.shape[:2]
            h, w = max(int(H * scale), 8), max(int(W * scale), 8)
            small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA); canvas = np.zeros_like(img)
            ox, oy = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1)); canvas[oy:oy + h, ox:ox + w] = small
            p = tmp / s.image_path.name; cv2.imwrite(str(p), canvas); paths.append(str(p))
            gt[s.sample_id] = [{"label": sh.label, "points": (sh.points * scale + [ox, oy]).tolist()} for sh in s.shapes]
        pred = {}
        for s, r in zip(val, predict_chunked(model, paths, conf=a.conf, imgsz=imgsz, device=a.device, retina_masks=True, batch=4)):
            cand = {}
            if r.masks is not None:
                for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    if len(xy) >= 3: cand.setdefault(names[int(c)], ([], []))[0].append(np.asarray(xy, np.float32)); cand[names[int(c)]][1].append(float(cf))
            objs = []
            for label, (polys, scores) in cand.items():
                for i in polygon_nms(polys, scores, 0.5, 0.8): objs.append({"label": label, "points": simplify(polys[i], 0.02).tolist()})
            pred[s.sample_id] = objs
        line = []
        for iou in (0.5, 0.75):
            res = score(pred, gt, iou_thr=iou, classes=tuple(names.values()))["per_class"]
            results.setdefault(str(scale), {})[str(iou)] = res
            line.append(f"IoU{iou}: " + "  ".join(f"{c[:8]} P/R/F1 {v['precision']:.2f}/{v['recall']:.2f}/{v['f1']:.2f}" for c, v in res.items()))
        print(f"scale {scale:4.2f} | " + "  ||  ".join(line), flush=True)
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True); Path(a.out_json).write_text(json.dumps({"weights": a.weights, "imgsz": imgsz, "conf": a.conf, "fold": a.fold, "results": results}, indent=1))


if __name__ == "__main__":
    main()
