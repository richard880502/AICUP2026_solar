"""Undo the false-colour palette on test IR images so the (grey-only) trained models can read them.

Finding (2026-10-07): 200 of the 696 test IR images (28.7%) are INFERNO false-colour; the training set has none (0 of 1046).
YOLO A fired no hotspot on them and drew ~40 sliver "panels" per image instead of ~110 real ones. Each pixel is mapped to the grey
level (0-255) of its nearest INFERNO colour; black canvas stays 0. Writes a test root whose IR images are all grey (EO is symlinked):

    python scripts/pipeline/ir_false_colour_to_gray.py --out-root data/processed/test_ir_gray
    python scripts/pipeline/predict_test.py --test-root data/processed/test_ir_gray --ir-weights <IR best.pt> --out <det.json>
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from scipy.spatial import cKDTree


def colourful(im):
    im = cv2.resize(im, (160, 128)).astype(int); d = np.abs(im[..., 0] - im[..., 1]) + np.abs(im[..., 1] - im[..., 2])
    return float((d > 30).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", default="data/raw/9_30_test_set")
    ap.add_argument("--out-root", default="data/processed/test_ir_gray")
    ap.add_argument("--median", action="store_true", help="3x3 median on the recovered grey-level map (removes JPEG colour jitter)")
    ap.add_argument("--match-range", action="store_true", help="map each converted image's p1-p99 (non-black) back to the training grey range 58-213 (undo the camera auto-stretch)")
    ap.add_argument("--list-out", default="outputs/experiments/test_IR_false_colour_images.json")
    a = ap.parse_args()
    os.makedirs(f"{a.out_root}/test/IR/image", exist_ok=True)
    if not os.path.exists(f"{a.out_root}/test/EO"): os.symlink(os.path.abspath(f"{a.test_root}/test/EO"), f"{a.out_root}/test/EO")
    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32); tree = cKDTree(lut)
    converted = []
    for p in sorted(glob.glob(f"{a.test_root}/test/IR/image/*.jpg")):
        k = "test/IR/image/" + os.path.basename(p); im = cv2.imread(p)
        if colourful(im) > 0.10:
            _, idx = tree.query(im.reshape(-1, 3).astype(np.float32)); g = idx.reshape(im.shape[:2]).astype(np.uint8); g[im.sum(2) < 30] = 0
            m = g > 0
            if a.median: g = np.where(m, cv2.medianBlur(g, 3), 0).astype(np.uint8)
            if a.match_range and m.sum() > 50:
                lo, hi = np.percentile(g[m], 1), np.percentile(g[m], 99); g = np.where(m, np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * (213 - 58) + 58, 6, 255), 0).astype(np.uint8)
            im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); converted.append(k)
        cv2.imwrite(f"{a.out_root}/{k}", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    json.dump(converted, open(a.list_out, "w")); print(f"converted {len(converted)} false-colour images")


if __name__ == "__main__":
    main()
