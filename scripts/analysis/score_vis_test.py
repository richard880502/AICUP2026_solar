"""Draw any per-panel test score file (outputs/predictions/panel_cls_<name>.npz) on the fixed 10 test images: panel colour = score (green 0 ... red 1, scores rank-normalised to [0,1] if --rank),
panels in the top-N carry the value, #29 hotspots outlined white (reference only).  Output: outputs/experiments/score_vis/<name>_{falsecolour,grey}.jpg
    python scripts/analysis/score_vis_test.py --name anythermal --top 746
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "scripts/analysis")
from compare_models_test import DEFAULT  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--top", type=int, default=746); a = ap.parse_args()
z = np.load(f"outputs/predictions/panel_cls_{a.name}.npz", allow_pickle=True); p = z["p"]; rows = json.loads(str(z["rows"])); thr = np.sort(p)[::-1][a.top - 1]; rk = np.argsort(np.argsort(p)) / (len(p) - 1)
by = {}
for i, r in enumerate(rows): by.setdefault(r["key"], {})[r["obj"]] = i
sub = json.load(open("outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json")); s29 = json.load(open("outputs/submissions/uploaded/final_official_claude_judged_s2.json")); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
out = Path("outputs/experiments/score_vis"); out.mkdir(parents=True, exist_ok=True); fc, gr = [], []
for n in DEFAULT:
    k = f"test/IR/image/test_{n}.jpg"; im = cv2.cvtColor(cv2.imread(f"data/processed/test_ir_gray/{k}", 0), cv2.COLOR_GRAY2BGR); cnt = 0
    for j, i in by.get(k, {}).items():
        pts = np.round(np.asarray(sub[k][j]["points"])).astype(np.int32); s = rk[i] ** 4; cv2.polylines(im, [pts], True, (0, int(255 * (1 - s)), int(255 * s)), 2, cv2.LINE_AA)
        if p[i] >= thr:
            cnt += 1; c = pts.mean(0).astype(int); t = f"{p[i]:.2f}"; cv2.putText(im, t, (c[0] - 12, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 2, cv2.LINE_AA); cv2.putText(im, t, (c[0] - 12, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1, cv2.LINE_AA)
    h29 = [o for o in s29[k] if o["label"] == "hotspot"]
    for o in h29: cv2.polylines(im, [np.round(np.asarray(o["points"])).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA)
    bar = np.zeros((20, im.shape[1], 3), np.uint8); cv2.putText(bar, f"test_{n} ({'false-colour' if k in cols else 'grey'}) | {a.name} top-{a.top}: {cnt} | #29 (white): {len(h29)}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    (fc if k in cols else gr).append(np.vstack([bar, cv2.resize(im, (640, 512))]))
def grid(t):
    t = t + [np.zeros_like(t[0])] * (len(t) % 2); return np.vstack([np.hstack([t[i], np.full((t[i].shape[0], 6, 3), 255, np.uint8), t[i + 1]]) for i in range(0, len(t), 2)])
cv2.imwrite(str(out / f"{a.name}_falsecolour.jpg"), grid(fc), [cv2.IMWRITE_JPEG_QUALITY, 88]); cv2.imwrite(str(out / f"{a.name}_grey.jpg"), grid(gr), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("saved", out)
