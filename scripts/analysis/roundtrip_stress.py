"""Palette stress test with LABELS: does the grey -> INFERNO -> JPEG -> inverse-LUT round trip (what we do to the 200 false-colour TEST images) hurt a model?

Held-out labelled images go through the same artefact chain; the model is scored on original vs round-tripped images (hotspot/panel P/R/F1, IoU 0.5).
Variants: plain (grey -> colour), stretch (p1-p99 autoscale before colouring, like a camera display), stretch+jpeg (JPEG q after colouring, as in the test files).

    python scripts/analysis/roundtrip_stress.py --weights outputs/checkpoints/IRd35_base/weights/best.pt --splits data/processed/splits_dense35.json --fold 1
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from ultralytics import YOLO

from pvdefect.datasets.labelme import load_train
from pvdefect.evaluation.proxy_metric import score
from pvdefect.inference.polygon import simplify
from pvdefect.inference.postprocess import polygon_nms
from pvdefect.inference.yolo_predict import predict_chunked

LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32); TREE = cKDTree(LUT)


def postprocess(g, post):
    """improved inversion: 'med' = 3x3 median on the grey-level map; 'hm' = map each image's p1-p99 of non-black pixels back to the training range (58-213)."""
    g = g.copy(); m = g > 5
    if 'med' in post: g = np.where(m, cv2.medianBlur(g, 3), 0).astype(np.uint8)
    if 'hm' in post and m.sum() > 50:
        lo, hi = np.percentile(g[m], 1), np.percentile(g[m], 99); g = np.where(m, np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * (213 - 58) + 58, 6, 255), 0).astype(np.uint8)
    return g


def roundtrip(gray, stretch, jpeg, inverse=True, post=''):
    g = gray.copy()
    if stretch:
        nz = g[g > 5]
        if nz.size: lo, hi = np.percentile(nz, 1), np.percentile(nz, 99); g = np.where(g > 5, np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255), 0).astype(np.uint8)
    col = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO); col[gray <= 5] = 0
    if jpeg: col = cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], 1)
    if not inverse: return col  # native-colour models read the false-colour image as is
    _, idx = TREE.query(col.reshape(-1, 3).astype(np.float32), workers=8); out = idx.reshape(gray.shape).astype(np.uint8); out[(col.sum(2) < 30)] = 0
    if post: out = postprocess(out, post)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True), ap.add_argument("--splits", required=True), ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train"), ap.add_argument("--conf", type=float, nargs="+", default=[0.5, 0.25]), ap.add_argument("--post", nargs="*", default=[], help="extra inversion variants, e.g. med hm med+hm (applied to the stretch and stretch+JPEG rows)"), ap.add_argument("--device", default="1"), ap.add_argument("--native-colour", action="store_true", help="model trained on INFERNO images: feed the coloured image directly (no inverse LUT); the 'original' row is the plain forward colouring")
    a = ap.parse_args(); sp = json.loads(Path(a.splits).read_text()); fo = dict(zip(sp["ids"], sp["fold"]))
    val = [s for s in load_train(a.train_root, "IR") if fo[s.sample_id] == a.fold]; model = YOLO(a.weights); names = model.names
    gt = {s.sample_id: [{"label": sh.label, "points": sh.points.tolist()} for sh in s.shapes] for s in val}
    variants = [("original", None, None, ""), ("round-trip plain", False, 0, ""), ("round-trip stretch", True, 0, ""), ("round-trip stretch+JPEG90", True, 90, "")]
    variants += [(f"stretch+JPEG90 + {po}", True, 90, po) for po in a.post]
    for tag, st, jp, po in variants:
        d = Path("data/cache/roundtrip") / tag.replace(" ", "_").replace("+", "_"); d.mkdir(parents=True, exist_ok=True); paths = []
        for s in val:
            g = cv2.imread(str(s.image_path), 0)
            if st is None:
                if a.native_colour: im = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO); im[g <= 5] = 0
                else: im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
            else: im = roundtrip(g, st, jp, inverse=not a.native_colour, post=po)
            p = d / f"{s.sample_id}.png"; cv2.imwrite(str(p), im); paths.append(str(p))
        allp = {}
        for s, r in zip(val, predict_chunked(model, paths, conf=min(a.conf), imgsz=640, device=a.device, retina_masks=True, batch=4)):
            cand = {}
            if r.masks is not None:
                for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    if len(xy) >= 3: cand.setdefault(names[int(c)], ([], []))[0].append(np.asarray(xy, np.float32)); cand[names[int(c)]][1].append(float(cf))
            allp[s.sample_id] = [{"label": l, "points": simplify(ps[i], 0.02).tolist(), "conf": sc[i]} for l, (ps, sc) in cand.items() for i in polygon_nms(ps, sc, 0.5, 0.8)]
        for c in sorted(a.conf, reverse=True):
            pred = {k: [o for o in v if o["label"] == "solar_panel" and o["conf"] >= 0.5 or o["label"] == "hotspot" and o["conf"] >= c] for k, v in allp.items()}
            r = score(pred, gt, iou_thr=0.5, classes=("hotspot", "solar_panel"))["per_class"]; h = r["hotspot"]
            print(f"{tag:26s} conf {c:.2f}: hotspot 預測 {h['n_pred']:4d} (真值 {h['n_gt']}) P {h['precision']:.2f} R {h['recall']:.2f} F1 {h['f1']:.2f} | 面板 F1 {r['solar_panel']['f1']:.2f}", flush=True)


if __name__ == "__main__":
    main()
