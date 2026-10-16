"""JEFFNet per-panel predictions drawn on a few TRAIN images: every panel polygon coloured by 1 - P(No-Anomaly) (green = normal ... red = anomalous) with its top class, GT hotspots outlined in white.
Output (local only): outputs/experiments/jeffnet/train_pred.jpg      python scripts/analysis/jeffnet_vis.py --device cuda:0
"""
import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, ".")
from jeffnet_probe import build, probs  # noqa: E402
from panel_crops import image_panels  # noqa: E402
from pvdefect.datasets.labelme import load_train  # noqa: E402

ABBR = {"Cell": "Cel", "Cell-Multi": "CeM", "Cracking": "Crk", "Diode": "Dio", "Diode-Multi": "DiM", "Hot-Spot": "HS", "Hot-Spot-Multi": "HSM", "No-Anomaly": "ok", "Offline-Module": "Off", "Shadowing": "Shd", "Soiling": "Soi", "Vegetation": "Veg"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args(); out = Path("outputs/experiments/jeffnet"); out.mkdir(parents=True, exist_ok=True)
    m, names = build(a.device); na = names.index("No-Anomaly"); random.seed(3)
    items = load_train("data/raw/9_16_train_set/train", "IR"); hot = [s for s in items if any(sh.label == "hotspot" for sh in s.shapes)]
    pick = random.sample([s for s in hot if len(s.shapes) >= 60], 2) + random.sample([s for s in hot if len(s.shapes) < 60], 3) + random.sample([s for s in items if all(sh.label != "hotspot" for sh in s.shapes) and len(s.shapes) < 60], 1); tiles = []
    for s in pick:
        g = cv2.imread(str(s.image_path), 0); P = [sh for sh in s.shapes if sh.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(sh.points, np.float32)) >= 150]
        C, _, _, _ = image_panels(g, [sh.points for sh in P]); pr = probs(m, C, a.device); im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); n_flag = 0
        for sh, p in zip(P, pr):
            sc = 1 - p[na]; col = (0, int(255 * (1 - sc)), int(255 * sc)); pts = np.round(np.asarray(sh.points)).astype(np.int32); cv2.polylines(im, [pts], True, col, 2, cv2.LINE_AA)
            if sh.label == "hotspot": cv2.polylines(im, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
            if sc >= 0.5:
                n_flag += 1; c = pts.mean(0).astype(int); t = f"{ABBR[names[int(p.argmax())]]}{sc:.2f}"
                cv2.putText(im, t, (c[0] - 14, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 2, cv2.LINE_AA); cv2.putText(im, t, (c[0] - 14, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1, cv2.LINE_AA)
        bar = np.zeros((20, im.shape[1], 3), np.uint8); cv2.putText(bar, f"{s.sample_id}  GT hot {sum(sh.label == 'hotspot' for sh in P)} | panels {len(P)} | JEFFNet non-normal>=0.5: {n_flag}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, cv2.resize(im, (640, 512))]))
    rows = [np.hstack([tiles[i], np.full((532, 6, 3), 255, np.uint8), tiles[i + 1]]) for i in range(0, len(tiles), 2)]; cv2.imwrite(str(out / "train_pred.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("saved", out / "train_pred.jpg")


if __name__ == "__main__":
    main()
