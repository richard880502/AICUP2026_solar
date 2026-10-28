"""Does fitting a quadrilateral to each predicted panel mask improve the boundary? (shrink validation, panels only)

Same protocol as eval_scaled.py (fold images shrunk x scale onto a black canvas). For every predicted solar_panel the polygon is made three ways:
  simp   current: approxPolyDP at 2% of the contour perimeter
  quad   convex hull reduced to 4 vertices (approxPolyDP with growing epsilon; minAreaRect if that fails)
  rect   cv2.minAreaRect (rotated rectangle)
and scored against the GT panels: mean IoU of the best-matching prediction, and the proxy F1 at IoU 0.5 / 0.75 / 0.9.
--fig writes a zoomed picture of the smallest panels (white = GT, red = simp, green = quad).

    python scripts/analysis/quad_fit_check.py --weights outputs/checkpoints/IR_f1_640_scale065/weights/best.pt --scales 1.0 0.5 0.35 --fig
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO

from pvdefect.datasets.labelme import load_train
from pvdefect.evaluation.proxy_metric import score
from pvdefect.inference.polygon import simplify
from pvdefect.inference.postprocess import polygon_nms
from pvdefect.inference.yolo_predict import predict_chunked


def to_quad(poly):
    hull = cv2.convexHull(np.asarray(poly, np.float32)); peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.005, 0.25, 60) * peri:
        a = cv2.approxPolyDP(hull, eps, True).reshape(-1, 2)
        if len(a) == 4: return a.astype(np.float32)
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def to_rect(poly):
    return cv2.boxPoints(cv2.minAreaRect(np.asarray(poly, np.float32))).astype(np.float32)


def valid(p):
    g = Polygon(p); return g.is_valid and g.area > 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--modality", default="IR")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.5, 0.35])
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--device", default="1")
    ap.add_argument("--fig", action="store_true")
    ap.add_argument("--out-json", default="outputs/experiments/quad_fit_check.json")
    a = ap.parse_args()
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    val = [s for s in load_train(a.train_root, a.modality) if fold_of[s.sample_id] == a.fold]
    model = YOLO(a.weights); names = model.names; rng = np.random.default_rng(0); out = {}
    for scale in a.scales:
        tmp = Path("data/cache/scaled_val") / f"q{scale}"; tmp.mkdir(parents=True, exist_ok=True); gt, paths = {}, []
        for s in val:
            img = cv2.imread(str(s.image_path)); H, W = img.shape[:2]; h, w = max(int(H * scale), 8), max(int(W * scale), 8)
            canvas = np.zeros_like(img); ox, oy = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
            canvas[oy:oy + h, ox:ox + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            p = tmp / s.image_path.name; cv2.imwrite(str(p), canvas); paths.append(str(p))
            gt[s.sample_id] = [{"label": sh.label, "points": (sh.points * scale + [ox, oy]).tolist()} for sh in s.shapes if sh.label == "solar_panel"]
        variants = {"simp": {}, "quad": {}, "rect": {}}
        for s, r in zip(val, predict_chunked(model, paths, conf=a.conf, imgsz=a.imgsz, device=a.device, retina_masks=True, batch=4)):
            polys, scores = [], []
            if r.masks is not None:
                for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    if len(xy) >= 3 and names[int(c)] == "solar_panel": polys.append(np.asarray(xy, np.float32)); scores.append(float(cf))
            keep = polygon_nms(polys, scores, 0.5, 0.8) if polys else []
            for name, fn in (("simp", lambda p: simplify(p, 0.02)), ("quad", to_quad), ("rect", to_rect)):
                variants[name][s.sample_id] = [{"label": "solar_panel", "points": fn(polys[i]).tolist()} for i in keep if valid(fn(polys[i]))]
        row = {}
        for name, pred in variants.items():
            ious = []
            for sid, g in gt.items():
                P = [Polygon(o["points"]).buffer(0) for o in pred[sid]]
                for o in g:
                    q = Polygon(o["points"]).buffer(0)
                    ious.append(max([q.intersection(p).area / max(q.union(p).area, 1e-9) for p in P if p.intersects(q)] or [0.0]))
            f1 = {str(t): score(pred, gt, iou_thr=t, classes=("solar_panel",))["per_class"]["solar_panel"]["f1"] for t in (0.5, 0.75, 0.9)}
            row[name] = {"mean_best_iou": float(np.mean(ious)), "f1": f1}
        out[str(scale)] = row
        print(f"scale {scale}: " + " | ".join(f"{n}: meanIoU {v['mean_best_iou']:.3f} F1@.5/.75/.9 {v['f1']['0.5']:.3f}/{v['f1']['0.75']:.3f}/{v['f1']['0.9']:.3f}" for n, v in row.items()), flush=True)
        if a.fig and scale == min(a.scales):
            tiles = []
            small = sorted([(Polygon(o["points"]).area, sid, i) for sid, g in gt.items() for i, o in enumerate(g)])[:: max(len(gt) // 6, 1)][:6]
            for _, sid, i in small:
                s = next(x for x in val if x.sample_id == sid); img = cv2.imread(str(tmp / s.image_path.name)); cx, cy = np.mean(gt[sid][i]["points"], 0); R = 40
                x0, y0 = int(max(cx - R, 0)), int(max(cy - R, 0)); big = 6
                crop = cv2.resize(img[y0:y0 + 2 * R, x0:x0 + 2 * R], None, fx=big, fy=big, interpolation=cv2.INTER_NEAREST)
                for pred_, col in ((variants["simp"][sid], (0, 0, 255)), (variants["quad"][sid], (0, 255, 0))):
                    for o in pred_: cv2.polylines(crop, [((np.array(o["points"]) - [x0, y0]) * big).astype(np.int32)], True, col, 1)
                cv2.polylines(crop, [((np.array(gt[sid][i]["points"]) - [x0, y0]) * big).astype(np.int32)], True, (255, 255, 255), 1)
                tiles.append(cv2.resize(crop, (360, 360)))
            fig = "outputs/experiments/quad_fit_check.jpg"; cv2.imwrite(fig, np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])])); print("figure:", fig)
    Path(a.out_json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
