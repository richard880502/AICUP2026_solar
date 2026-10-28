"""Detection (box) versions of an existing YOLO-seg IR dataset, to test whether the hotspot decision should come from a detector instead of the seg model.

  --mode panel  the same two classes (0 solar_panel, 1 hotspot), box = tight axis-aligned box of each polygon.
  --mode spot   ONE class (0 hot_spot): LOCAL bright spots inside hotspot panels.  A rectified panel crop minus the median of its neighbour panels, minus a heavy low-pass
                (removes whole-panel / column gradients), thresholded at max(--min-peak, --frac * peak); each connected blob -> a box in image coordinates.  Hotspot panels
                without any local blob (whole-panel-warm 'area' type) get their whole-panel box.  Normal panels contribute no box (their bright blobs are background).

Images are symlinked; val = the base val.  The derivation of the spot boxes uses the image itself (also for the synthetic transplant images, whose pasted residual is visible).

    python scripts/pipeline/make_det_dataset.py --base IR_fold1_transplant_v6a --mode panel --name IR_fold1_transplant_v6a_detpanel
    python scripts/pipeline/make_det_dataset.py --base IR_fold1_transplant_v6a --mode spot  --name IR_fold1_transplant_v6a_detspot
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
from panel_crops import H, W, image_panels, normalise, upright  # noqa: E402
from panel_roi import quad_of  # noqa: E402


def read(p):
    out = []
    for l in Path(p).read_text().split("\n"):
        v = l.split()
        if len(v) >= 7: out.append((int(v[0]), np.array(v[1:], np.float32).reshape(-1, 2)))
    return out


def box_line(cls, pts, w, h):
    x0, y0 = np.clip(pts.min(0), 0, [w, h]); x1, y1 = np.clip(pts.max(0), 0, [w, h])
    return f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n" if x1 - x0 > 1 and y1 - y0 > 1 else ""


def spot_boxes(g, labs, min_peak, frac, min_px):
    """boxes (list of 4x2 point arrays in pixel coords) for every hotspot polygon of one image."""
    h, w = g.shape; gn = normalise(g); polys = [p * [w, h] for _, p in labs]; C, X, Q, _ = image_panels(gn, polys); out = []; stats = {"spot": 0, "whole": 0}
    for (cls, p), c, x, q in zip(labs, C, X, Q):
        if cls != 1: continue
        r = c.astype(np.float32) - x.astype(np.float32); lp = r - cv2.GaussianBlur(r, (0, 0), 9); inner = np.zeros_like(lp, bool); inner[5:-5, 4:-4] = True; peak = float(lp[inner].max())
        found = []
        if peak >= min_peak:
            m = ((lp > max(min_peak, frac * peak)) & inner).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
            for i in range(1, n):
                if st[i, 4] < min_px: continue
                x0, y0, bw, bh = st[i, :4]; pad = 2; box = np.array([[x0 - pad, y0 - pad], [x0 + bw + pad, y0 - pad], [x0 + bw + pad, y0 + bh + pad], [x0 - pad, y0 + bh + pad]], np.float32)
                Mi = cv2.getPerspectiveTransform(np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32), upright(q.reshape(4, 2)).astype(np.float32)); found.append(cv2.perspectiveTransform(box[None], Mi)[0])
        if found: out += found; stats["spot"] += len(found)
        else: out.append(p * [w, h]); stats["whole"] += 1
    return out, stats


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--mode", choices=["panel", "spot"], required=True); ap.add_argument("--name", required=True); ap.add_argument("--out-root", default="data/processed/yolo")
    ap.add_argument("--min-peak", type=float, default=18.0); ap.add_argument("--frac", type=float, default=0.5); ap.add_argument("--min-px", type=int, default=6); a = ap.parse_args()
    base = Path(a.out_root).resolve() / a.base; out = Path(a.out_root).resolve() / a.name; tot = {"spot": 0, "whole": 0, "boxes": 0}
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True); (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for p in sorted((base / "images" / split).iterdir()):
            q = out / "images" / split / p.name
            if not (q.is_symlink() or q.exists()): os.symlink(os.path.realpath(p), q)
            labs = read(base / "labels" / split / f"{p.stem}.txt"); g = cv2.imread(str(p), 0); h, w = g.shape; lines = ""
            if a.mode == "panel": lines = "".join(box_line(c, pts * [w, h], w, h) for c, pts in labs)
            elif any(c == 1 for c, _ in labs):
                boxes, st = spot_boxes(g, labs, a.min_peak, a.frac, a.min_px); lines = "".join(box_line(0, b, w, h) for b in boxes); tot["spot"] += st["spot"]; tot["whole"] += st["whole"]
            tot["boxes"] += lines.count("\n"); (out / "labels" / split / f"{p.stem}.txt").write_text(lines)
    names = "  0: solar_panel\n  1: hotspot\n" if a.mode == "panel" else "  0: hot_spot\n"
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n{names}")
    print(f"{a.name}: {tot['boxes']} boxes" + (f" (local spots {tot['spot']}, whole-panel fallbacks {tot['whole']})" if a.mode == "spot" else "") + f" -> {out}/data.yaml")


if __name__ == "__main__":
    main()
