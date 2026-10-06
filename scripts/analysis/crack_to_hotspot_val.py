"""End-to-end offline test: derive IR hotspots from EO crack detections (panel-layout matching) vs. the IR YOLO's own hotspots.

Validation fold images only. EO: YOLO-EO crack + panel polygons (native size). IR: YOLO-IR candidate polygons (panel + hotspot classes),
IR images optionally shrunk by --scales (test IR panels are ~2x smaller than train; the IR YOLO's hotspot recall collapses there,
but the EO crack detector and the layout matcher do not depend on how visible the hot spot is). Scored against GT hotspots with the proxy
metric (precision / recall / F1 at IoU>=0.5). Uses predicted polygons for BOTH modalities.

    python scripts/analysis/crack_to_hotspot_val.py --device 0
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from pvdefect.datasets.labelme import load_train
from pvdefect.evaluation.proxy_metric import score
from pvdefect.inference.panel_match import best_transform, centres_sizes, map_to_ir
from pvdefect.inference.polygon import simplify
from pvdefect.inference.postprocess import polygon_nms
from pvdefect.inference.yolo_predict import predict_chunked


def run(model, paths, imgsz, device, conf):
    out = []
    for r in predict_chunked(model, paths, conf=conf, imgsz=imgsz, device=device, retina_masks=True, batch=2):
        cand = {}
        if r.masks is not None:
            for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if len(xy) >= 3: cand.setdefault(model.names[int(c)], ([], []))[0].append(np.asarray(xy, np.float32)); cand[model.names[int(c)]][1].append(float(cf))
        objs = []
        for label, (polys, sc) in cand.items():
            for i in polygon_nms(polys, sc, 0.5, 0.8): objs.append((label, simplify(polys[i], 0.02), sc[i]))
        out.append(objs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eo-weights", default="outputs/checkpoints/yolo11s_EO_f1_960/weights/best.pt")
    ap.add_argument("--ir-weights", default="outputs/checkpoints/yolo11s_IR_f1_640/weights/best.pt")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.5, 0.35])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--tmp", default="data/cache/scaled_val_ir")
    a = ap.parse_args()
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    eo = {s.sample_id: s for s in load_train(a.train_root, "EO") if fold_of[s.sample_id] == a.fold}
    ir = {s.sample_id: s for s in load_train(a.train_root, "IR") if fold_of[s.sample_id] == a.fold}
    ids = sorted(eo)
    eo_pred = dict(zip(ids, run(YOLO(a.eo_weights), [str(eo[i].image_path) for i in ids], 960, a.device, a.conf)))
    n_crack = sum(1 for i in ids for l, _, _ in eo_pred[i] if l == "crack")
    print(f"fold {a.fold}: {len(ids)} pairs | EO crack detections {n_crack}")
    ir_model = YOLO(a.ir_weights); rng = np.random.default_rng(0)
    for scale in a.scales:
        tmp = Path(a.tmp) / f"s{scale}"; tmp.mkdir(parents=True, exist_ok=True); paths, gt, off = [], {}, {}
        for i in ids:
            img = cv2.imread(str(ir[i].image_path)); H, W = img.shape[:2]; h, w = max(int(H * scale), 8), max(int(W * scale), 8)
            canvas = np.zeros_like(img); ox, oy = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
            canvas[oy:oy + h, ox:ox + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            p = tmp / ir[i].image_path.name; cv2.imwrite(str(p), canvas); paths.append(str(p))
            gt[i] = [{"label": "hotspot", "points": (sh.points * scale + [ox, oy]).tolist()} for sh in ir[i].shapes if sh.label == "hotspot"]
        ir_pred = dict(zip(ids, run(ir_model, paths, 640, a.device, a.conf)))
        yolo_h, mapped_h, union_h, n_map = {}, {}, {}, 0
        for i in ids:
            cands = [(l, p, c) for l, p, c in ir_pred[i]]
            yolo_h[i] = [{"label": "hotspot", "points": p.tolist()} for l, p, c in cands if l == "hotspot"]
            cracks = [p for l, p, c in eo_pred[i] if l == "crack"]
            m = []
            if cracks and cands:
                ce, se = centres_sizes([p for _, p, _ in eo_pred[i]]); ci, si = centres_sizes([p for _, p, _ in cands])
                s_, t_, inl = best_transform(ce, se, ci, si)
                for cp in cracks[: a.cap]:
                    j = map_to_ir(centres_sizes([cp])[0][0], s_, t_, ci, si)
                    if j is not None: m.append({"label": "hotspot", "points": cands[j][1].tolist()})
            n_map += len(m); mapped_h[i] = m
            union_h[i] = yolo_h[i] + [o for o in m if all(o["points"] != y["points"] for y in yolo_h[i])]
        n_gt = sum(len(v) for v in gt.values())
        print(f"\nIR scale {scale}: GT hotspots {n_gt} | mapped-from-crack {n_map}")
        for name, pred in (("IR YOLO hotspot alone", yolo_h), ("EO crack -> IR panel", mapped_h), ("union of both", union_h)):
            r = score(pred, gt, iou_thr=0.5, classes=("hotspot",))["per_class"]["hotspot"]
            print(f"  {name:24s} predicted {r['n_pred']:4d} | TP {r['tp']:4d} | P {r['precision']:.2f} R {r['recall']:.2f} F1 {r['f1']:.2f}", flush=True)


if __name__ == "__main__":
    main()
