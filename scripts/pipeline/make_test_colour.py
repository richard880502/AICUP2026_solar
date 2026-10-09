"""Test IR root where EVERY image is false-colour (colour-only models): the 200 real INFERNO images are copied unchanged, the 496 grey ones are coloured forward
(grey -> INFERNO, black background kept black). No inverse LUT, so the lossy colour->grey step disappears.

    python scripts/pipeline/make_test_colour.py --out-root data/processed/test_ir_colour
"""
import argparse
import glob
import json
import os
import shutil

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--test-root", default="data/raw/9_30_test_set"); ap.add_argument("--out-root", default="data/processed/test_ir_colour"); ap.add_argument("--list", default="outputs/experiments/test_IR_false_colour_images.json")
    a = ap.parse_args(); cols = set(json.load(open(a.list))); os.makedirs(f"{a.out_root}/test/IR/image", exist_ok=True)
    if not os.path.exists(f"{a.out_root}/test/EO"): os.symlink(os.path.abspath(f"{a.test_root}/test/EO"), f"{a.out_root}/test/EO")
    n = [0, 0]
    for p in sorted(glob.glob(f"{a.test_root}/test/IR/image/*.jpg")):
        k = "test/IR/image/" + os.path.basename(p); out = f"{a.out_root}/{k}"
        if k in cols: shutil.copyfile(p, out); n[0] += 1
        else:
            g = cv2.imread(p, 0); c = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO); c[g <= 5] = 0; cv2.imwrite(out, c, [cv2.IMWRITE_JPEG_QUALITY, 95]); n[1] += 1
    print(f"copied {n[0]} real false-colour images, coloured {n[1]} grey images -> {a.out_root}")


if __name__ == "__main__":
    main()
