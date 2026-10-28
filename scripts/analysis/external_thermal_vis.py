"""Visualise the external thermal detector (thermal_yolov8n_best.pt) on train (with GT hotspots) and on the fixed 10 test images (with #29 hotspots for reference).

Boxes: coloured by class with confidence; GT / #29 hotspot polygons in green.  Output (local only, competition images): outputs/experiments/ext_thermal/{train,test_falsecolour,test_grey}.jpg
    python scripts/analysis/external_thermal_vis.py --device 0
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, ".")
from compare_models_test import DEFAULT  # noqa: E402
from pvdefect.datasets.labelme import load_train  # noqa: E402

OUT = Path("outputs/experiments/ext_thermal"); COL = {"SingleHotSpot": (0, 0, 255), "MultiHotSpot": (0, 80, 255), "SingleDiode": (255, 0, 255), "MultiDiode": (200, 0, 200), "SingleByPassed": (255, 200, 0), "MultiByPassed": (255, 150, 0), "StringOpenCircuit": (0, 255, 255), "StringReversedPolarity": (128, 128, 128)}
ABBR = {"SingleHotSpot": "SH", "MultiHotSpot": "MH", "SingleDiode": "SD", "MultiDiode": "MD", "SingleByPassed": "SB", "MultiByPassed": "MB", "StringOpenCircuit": "OC", "StringReversedPolarity": "RP"}


def draw(img, r, names, ref_polys, title):
    im = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for p in ref_polys: cv2.polylines(im, [np.round(p).astype(np.int32)], True, (0, 220, 0), 2, cv2.LINE_AA)
    if r.boxes is not None:
        for (x0, y0, x1, y1), c, cf in zip(r.boxes.xyxy.cpu().numpy().astype(int), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
            n = names[c]
            if n == "solar_panel": continue
            cv2.rectangle(im, (x0, y0), (x1, y1), COL.get(n, (255, 255, 255)), 1); t = f"{ABBR.get(n, n)}{cf:.2f}"
            cv2.putText(im, t, (x0, max(y0 - 2, 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 2, cv2.LINE_AA); cv2.putText(im, t, (x0, max(y0 - 2, 9)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, COL.get(n, (255, 255, 255)), 1, cv2.LINE_AA)
    bar = np.zeros((20, im.shape[1], 3), np.uint8); cv2.putText(bar, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, cv2.resize(im, (640, 512))])


def grid(tiles, cols=2):
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % cols); return np.vstack([np.hstack([np.hstack([t, np.full((t.shape[0], 6, 3), 255, np.uint8)]) for t in tiles[i:i + cols]]) for i in range(0, len(tiles), cols)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="0"); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--weights", default="data/external/solar-defect-models/thermal_yolov8n_best.pt"); ap.add_argument("--out", default=str(OUT)); a = ap.parse_args(); globals()["OUT"] = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    m = YOLO(a.weights); random.seed(3)
    items = load_train("data/raw/9_16_train_set/train", "IR"); hot = [s for s in items if any(sh.label == "hotspot" for sh in s.shapes)]; dense = [s for s in hot if len(s.shapes) >= 60]; close = [s for s in hot if len(s.shapes) < 60]
    pick = random.sample(dense, 2) + random.sample(close, 3) + random.sample([s for s in items if all(sh.label != "hotspot" for sh in s.shapes)], 1); tiles = []
    for s in pick:
        g = cv2.imread(str(s.image_path), 0); r = m.predict(str(s.image_path), conf=a.conf, device=a.device, verbose=False)[0]; gt = [np.asarray(sh.points) for sh in s.shapes if sh.label == "hotspot"]
        tiles.append(draw(g, r, m.names, gt, f"TRAIN {s.sample_id}  GT hotspots (green) {len(gt)} | boxes {0 if r.boxes is None else len(r.boxes)}"))
    cv2.imwrite(str(OUT / "train.jpg"), grid(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    s29 = json.load(open("outputs/submissions/uploaded/final_official_claude_judged_s2.json")); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); fc, gr = [], []
    for i in DEFAULT:
        k = f"test/IR/image/test_{i}.jpg"; p = f"data/processed/test_ir_gray/{k}"; r = m.predict(p, conf=a.conf, device=a.device, verbose=False)[0]; ref = [np.asarray(o["points"]) for o in s29[k] if o["label"] == "hotspot"]
        t = draw(cv2.imread(p, 0), r, m.names, ref, f"TEST test_{i} ({'false-colour' if k in cols else 'grey'})  #29 hotspots (green) {len(ref)} | boxes {0 if r.boxes is None else len(r.boxes)}"); (fc if k in cols else gr).append(t)
    cv2.imwrite(str(OUT / "test_falsecolour.jpg"), grid(fc), [cv2.IMWRITE_JPEG_QUALITY, 88]); cv2.imwrite(str(OUT / "test_grey.jpg"), grid(gr), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("saved", OUT)


if __name__ == "__main__":
    main()
