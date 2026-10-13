"""Draw the current best IR predictions (#19: A model, hotspot conf 0.1) on every test IR image, for visual inspection.

Polygons come from the uploaded submission (exactly what was scored); hotspot confidences come from re-running the A model with the
same inference settings and matching polygons by IoU >= 0.5 ("?" if no match).

Output (local only, contains competition images -> gitignored), under outputs/experiments/test_ir_vis/:
  images/<id>.jpg          [original test image | grey model input], hotspots red with confidence, panels thin green
  sheet_falsecolour.jpg    false-colour test images with the most predicted hotspots
  sheet_grey.jpg           originally grey test images with the most predicted hotspots
  sheet_random.jpg         random test images that have at least one predicted hotspot
  sheet_no_hotspot.jpg     random test images without any predicted hotspot

    python scripts/analysis/visualize_test_ir.py --device 0
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline")
from consistency_filter import detect  # noqa: E402

OUT = Path("outputs/experiments/test_ir_vis")
SUB = "outputs/submissions/uploaded/final_official_A_gray_c0.1.json"
WEIGHTS = "outputs/checkpoints/IR_f1_640_scale065/weights/best.pt"


def draw(img, objs, confs):
    img = img.copy()
    for o in objs:
        if o["label"] == "solar_panel": cv2.polylines(img, [np.round(o["points"]).astype(np.int32)], True, (0, 200, 0), 1, cv2.LINE_AA)
    for o, c in zip([o for o in objs if o["label"] == "hotspot"], confs):
        p = np.round(o["points"]).astype(np.int32); cv2.polylines(img, [p], True, (0, 0, 255), 2, cv2.LINE_AA)
        x, y = p[:, 0].min(), max(p[:, 1].min() - 3, 10); t = "?" if c is None else f"{c:.2f}"
        cv2.putText(img, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(img, t, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def header(img, text):
    bar = np.zeros((22, img.shape[1], 3), np.uint8); cv2.putText(bar, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def sheet(paths, out, cols=2, width=900):
    if not paths: return
    ims = [cv2.imread(str(p)) for p in paths]; ims = [cv2.resize(i, (width, int(i.shape[0] * width / i.shape[1]))) for i in ims]
    h = max(i.shape[0] for i in ims); ims = [np.vstack([i, np.zeros((h - i.shape[0], width, 3), np.uint8)]) for i in ims]
    while len(ims) % cols: ims.append(np.zeros_like(ims[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(ims[r:r + cols]) for r in range(0, len(ims), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="0"); ap.add_argument("--per-sheet", type=int, default=12)
    ap.add_argument("--sub", default=SUB); ap.add_argument("--weights", default=WEIGHTS); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--weights-grey", default=None, help="model whose confidences are shown on the originally grey images (hybrid submissions)"); a = ap.parse_args(); out_dir = Path(a.out)
    sub = json.load(open(a.sub)); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    keys = sorted(k for k in sub if "/IR/" in k); grey = [f"data/processed/test_ir_gray/{k}" for k in keys]
    det = dict(zip(keys, detect(YOLO(a.weights), grey, 0.1, a.device)))
    if a.weights_grey:
        gk = [k for k in keys if k not in cols]; det.update(dict(zip(gk, detect(YOLO(a.weights_grey), [f'data/processed/test_ir_gray/{k}' for k in gk], 0.1, a.device))))
    (out_dir / "images").mkdir(parents=True, exist_ok=True); n_hot = {}; matched = total = 0
    for k, g in zip(keys, grey):
        hs = [o for o in sub[k] if o["label"] == "hotspot"]; rh = [(Polygon(o["points"]).buffer(0), o["conf"]) for o in det[k] if o["label"] == "hotspot"]; confs = []
        for o in hs:
            P = Polygon(o["points"]).buffer(0); best = max(((P.intersection(q).area / max(P.union(q).area, 1e-9), c) for q, c in rh), default=(0, None))
            confs.append(best[1] if best[0] >= 0.5 else None); total += 1; matched += best[0] >= 0.5
        raw = cv2.imread(f"data/raw/9_30_test_set/{k}"); gi = cv2.imread(g); kind = "false-colour" if k in cols else "grey"
        left = header(draw(raw, sub[k], confs), f"{Path(k).stem}  original ({kind})"); right = header(draw(gi, sub[k], confs), f"model input  hotspots {len(hs)}  panels {sum(o['label'] == 'solar_panel' for o in sub[k])}")
        cv2.imwrite(str(out_dir / "images" / f"{Path(k).stem}.jpg"), np.hstack([left, np.full((left.shape[0], 6, 3), 255, np.uint8), right]), [cv2.IMWRITE_JPEG_QUALITY, 90]); n_hot[k] = len(hs)
    print(f"畫了 {len(keys)} 張；hotspot {total} 個，其中 {matched} 個對到重跑的信心值")
    p = lambda k: out_dir / "images" / f"{Path(k).stem}.jpg"; random.seed(0)
    fc = sorted([k for k in keys if k in cols and n_hot[k]], key=lambda k: -n_hot[k]); gr = sorted([k for k in keys if k not in cols and n_hot[k]], key=lambda k: -n_hot[k])
    sheet([p(k) for k in fc[:a.per_sheet]], out_dir / "sheet_falsecolour.jpg"); sheet([p(k) for k in gr[:a.per_sheet]], out_dir / "sheet_grey.jpg")
    sheet([p(k) for k in random.sample([k for k in keys if n_hot[k]], a.per_sheet)], out_dir / "sheet_random.jpg")
    sheet([p(k) for k in random.sample([k for k in keys if not n_hot[k]], a.per_sheet)], out_dir / "sheet_no_hotspot.jpg")
    print("有 hotspot 的圖：偽彩色", len(fc), "/", sum(k in cols for k in keys), "；灰階", len(gr), "/", sum(k not in cols for k in keys))


if __name__ == "__main__":
    main()
