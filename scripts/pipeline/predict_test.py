"""Run YOLO-seg models on the test set and write a submission JSON (+ run the official format check).

    python scripts/pipeline/predict_test.py --ir-weights <best.pt> --eo-weights <best.pt> \
        --ir-conf 0.5 --eo-conf 0.5 --out outputs/submissions/baseline.json

A modality without weights is written as empty lists. ``reason`` for hotspot/crack is the most
frequent training sentence for that class (plan §25 "Method A: canonical sentence"); it is a
placeholder until the text side (retrieval / VLM) exists.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from pvdefect.datasets.labelme import DEFECT_OF, load_train, test_keys
from pvdefect.inference.polygon import fit_quad, simplify
from pvdefect.inference.postprocess import polygon_nms
from pvdefect.inference.submission import obj, official_check, write_submission
from pvdefect.inference.yolo_predict import predict_chunked

SHAPES = {"raw": lambda p: p, "simp0.02": lambda p: simplify(p, 0.02), "quad": fit_quad}


def canonical_reason(train_root: str, modality: str, baseline_json: str = "data/processed/reason_baseline.json") -> str:
    """Prefer the BERTScore-medoid sentence from scripts/text/text_baseline.py; fall back to the most frequent one."""
    p = Path(baseline_json)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))[DEFECT_OF[modality]]
    c = Counter(sh.reason for s in load_train(train_root, modality) for sh in s.shapes
                if sh.label == DEFECT_OF[modality] and sh.reason)
    return c.most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", default="data/raw/9_30_test_set")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--make-submission", default="data/raw/9_16_train_set/make_submission.py")
    ap.add_argument("--eo-weights"), ap.add_argument("--ir-weights")
    ap.add_argument("--panel-conf", type=float, default=0.5, help="confidence cut-off for solar_panel (both modalities)")
    ap.add_argument("--crack-conf", type=float, default=0.5), ap.add_argument("--hotspot-conf", type=float, default=0.5)
    ap.add_argument("--nms-iou", type=float, default=0.5, help="polygon NMS: drop same-class duplicates at IoU >= this (>1 disables)")
    ap.add_argument("--nms-iomin", type=float, default=0.8, help="polygon NMS: drop fragments with >= this share inside a kept polygon (>1 disables)")
    ap.add_argument("--eo-imgsz", type=int, default=960, help="must match the training imgsz")
    ap.add_argument("--ir-imgsz", type=int, default=640, help="must match the training imgsz")
    ap.add_argument("--shape", default="simp0.02", choices=SHAPES)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=None, help="only the first N images per modality (smoke runs)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    keys = test_keys(a.test_root)
    fn = SHAPES[a.shape]
    preds: dict[str, list[dict]] = {}
    for mod, weights, conf, imgsz in (("EO", a.eo_weights, a.crack_conf, a.eo_imgsz), ("IR", a.ir_weights, a.hotspot_conf, a.ir_imgsz)):
        if not weights:
            continue
        mkeys = [k for k in keys if f"/{mod}/" in k][: a.limit]
        reason = canonical_reason(a.train_root, mod)
        model = YOLO(weights)
        thr = {"solar_panel": a.panel_conf, DEFECT_OF[mod]: conf}
        for k, r in zip(mkeys, predict_chunked(model, [str(Path(a.test_root) / k) for k in mkeys], conf=max(min(thr.values()), 0.01),
                                               imgsz=imgsz, device=a.device, retina_masks=True)):
            cand = {}  # label -> (polygons, scores): per-class confidence cut-off, then polygon NMS
            if r.masks is not None:
                for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    label = model.names[int(c)]
                    if len(xy) >= 3 and cf >= thr[label]:
                        cand.setdefault(label, ([], []))[0].append(np.asarray(xy, np.float32)); cand[label][1].append(float(cf))
            objs = []
            for label, (polys, scores) in cand.items():
                for i in polygon_nms(polys, scores, a.nms_iou, a.nms_iomin):
                    objs.append(obj(label, fn(polys[i]), None if label == "solar_panel" else reason))
            preds[k] = objs
        print(f"{mod}: {len(mkeys)} images, {sum(len(preds[k]) for k in mkeys)} objects")

    write_submission(preds, keys, a.out)
    errs = official_check(a.out, a.make_submission, keys)
    print("official format check:", "OK" if not errs else errs[:5])


if __name__ == "__main__":
    main()
