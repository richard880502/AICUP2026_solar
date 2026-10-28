"""Detailed TRAIN evaluation of the external thermal detector (no training): per-panel score = max box confidence of boxes whose centre is inside the panel polygon.
Reports AUROC / AP, panel-level P/R/F1 at several confidence thresholds, and breakdowns by hotspot type, dense vs close-up scenes, and strict site group.
    python scripts/analysis/external_thermal_train_eval.py --device 0
"""
import argparse
import json
import sys

import cv2
import numpy as np
from shapely.geometry import Point, Polygon
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
from make_transplant import hotspot_type  # noqa: E402
from pvdefect.datasets.labelme import load_train  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--device", default="0"); a = ap.parse_args()
from ultralytics import YOLO
m = YOLO("data/external/solar-defect-models/thermal_yolov8n_best.pt"); st = json.load(open("data/processed/splits_strict.json")); gid = dict(zip(st["ids"], st["group"]))
S, Y, T, D, G = [], [], [], [], []
items = load_train("data/raw/9_16_train_set/train", "IR")
for b in range(0, len(items), 16):
    chunk = items[b:b + 16]
    for s, r in zip(chunk, m.predict([str(s.image_path) for s in chunk], conf=0.01, device=a.device, verbose=False)):
        P = [sh for sh in s.shapes if sh.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(sh.points, np.float32)) >= 150]
        if not P: continue
        g = cv2.imread(str(s.image_path), 0); polys = [Polygon(sh.points).buffer(0) for sh in P]; sc = np.zeros(len(P))
        if r.boxes is not None:
            for (x0, y0, x1, y1), cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                pt = Point((x0 + x1) / 2, (y0 + y1) / 2)
                for j, p in enumerate(polys):
                    if p.contains(pt): sc[j] = max(sc[j], cf); break
        for sh, v in zip(P, sc):
            S.append(v); Y.append(int(sh.label == "hotspot")); T.append(hotspot_type(g, P, sh) if sh.label == "hotspot" else "normal"); D.append(len(s.shapes) >= 60); G.append(gid.get(s.sample_id, -1))
S, Y, T, D, G = map(np.array, (S, Y, T, D, G))
print(f"train panels {len(Y)} (hotspots {Y.sum()}) | AUROC {roc_auc_score(Y, S):.3f} AP {average_precision_score(Y, S):.3f}")
for thr in (0.1, 0.25, 0.4, 0.5):
    p = S >= thr; tp = (p & (Y == 1)).sum(); print(f"  conf>={thr}: flagged {p.sum():5d} | TP {tp:3d} FP {(p & (Y == 0)).sum():5d} | precision {tp / max(p.sum(), 1):.2f} recall {tp / Y.sum():.2f} F1 {2 * tp / (p.sum() + Y.sum()):.2f}")
print("recall at conf>=0.25 by hotspot type:", {t: f"{((S >= 0.25) & (T == t)).sum()}/{(T == t).sum()}" for t in ("point", "spread", "area")})
for name, m_ in (("dense scenes (>=60 panels)", D), ("close-ups", ~D)):
    if (Y[m_] == 1).any() and (Y[m_] == 0).any():
        p = (S >= 0.25) & m_; tp = (p & (Y == 1)).sum(); print(f"{name:26s}: panels {m_.sum():5d}, hot {(Y[m_] == 1).sum():3d} | AUROC {roc_auc_score(Y[m_], S[m_]):.3f} | conf>=0.25 precision {tp / max(p.sum(), 1):.2f} recall {tp / (Y[m_] == 1).sum():.2f}")
res = []
for g in sorted(set(G[Y == 1])):
    mm = G == g
    if (Y[mm] == 0).any(): res.append((int(g), int((Y[mm] == 1).sum()), roc_auc_score(Y[mm], S[mm]), ((S[mm] >= 0.25) & (Y[mm] == 1)).sum() / (Y[mm] == 1).sum()))
print("per site group (group, n_hot, AUROC, recall@0.25):", [(g, n, round(au, 3), round(rc, 2)) for g, n, au, rc in res])
print("median group AUROC", round(float(np.median([r[2] for r in res])), 3), "| groups with AUROC < 0.9:", sum(r[2] < 0.9 for r in res), "of", len(res))
