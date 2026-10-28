"""Hand-written, label-free 'local anomaly vs neighbours' scores evaluated on ALL train panels (real labels): AUROC / AP overall and per hotspot type, dense scenes capped.

score_k are physically motivated (panel minus neighbour median, minus a heavy low-pass that removes whole-panel / column gradients):
  peak   max of the high-passed residual     blob   area share above 0.5*peak and above a floor     ptile  99th percentile
"""
import json
import cv2
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

z = np.load("data/cache/panel_cls/train_n.npz", allow_pickle=True); C = z["crops"].astype(np.float32); X = z["ctx"].astype(np.float32); rows = json.loads(str(z["rows"]))
y = np.array([r["label"] for r in rows]); typ = np.array([r["type"] for r in rows]); dense = np.array([r["dense"] for r in rows]); size = np.array([r["size"] for r in rows])
R = C - X; LP = np.stack([r - cv2.GaussianBlur(r, (0, 0), 10) for r in R]); inner = LP[:, 6:-6, 5:-5].reshape(len(R), -1); raw = R[:, 6:-6, 5:-5].reshape(len(R), -1)
feat = {"hp_peak": inner.max(1), "hp_p99": np.percentile(inner, 99, axis=1), "hp_top1%mean": np.sort(inner, 1)[:, -40:].mean(1), "hp_area>20": (inner > 20).mean(1), "hp_area>35": (inner > 35).mean(1),
        "raw_peak": raw.max(1), "raw_median(area-type)": np.median(raw, 1), "std": raw.std(1)}
keep = ~(dense & (y == 0) & (np.random.default_rng(0).random(len(y)) > 0.3))  # thin out the many dense-scene normals so one site does not dominate
print(f"panels {len(y)} (hot {y.sum()}): AUROC / AP (all) | AUROC per type: point / spread / area")
for k, v in feat.items():
    t = " / ".join(f"{roc_auc_score(y[(typ == ty) | (y == 0)], v[(typ == ty) | (y == 0)]):.3f}" for ty in ("point", "spread", "area"))
    print(f"  {k:22s} AUROC {roc_auc_score(y, v):.3f} AP {average_precision_score(y, v):.3f} | {t}")

# --- guard against the dense-scene panel (181 frames of ONE physical panel) inflating the numbers: weight hot panels so every strict group counts equally
grp = np.array([r["group"] for r in rows]); w = np.ones(len(y))
for g in set(grp[y == 1]): w[(grp == g) & (y == 1)] = 1.0 / (grp[y == 1] == g).sum()
w[y == 1] *= (y == 0).sum() / max(w[y == 1].sum(), 1e-9) * 0.0 + 1.0  # keep relative weights, only reweight positives within groups
print("group-balanced hot weights: AUROC per feature (each strict group counts once)")
for k in ("hp_peak", "hp_p99", "hp_top1%mean", "std"):
    print(f"  {k:14s} balanced AUROC {roc_auc_score(y, feat[k], sample_weight=w):.3f}")
per_group = []
for g in sorted(set(grp[y == 1])):
    m = (grp == g) | (y == 0) & (np.random.default_rng(1).random(len(y)) < 0.2)
    if (y[m] == 1).sum() >= 1 and (y[m] == 0).sum() >= 1: per_group.append((g, int((y[m] == 1).sum()), roc_auc_score(y[m], feat["hp_top1%mean"][m])))
print("hp_top1%mean per hot-bearing group AUROC (group, n_hot, AUROC):", [(g, n, round(a, 3)) for g, n, a in per_group])
print("median over groups:", round(float(np.median([a for _, _, a in per_group])), 3), "| groups with AUROC < 0.9:", sum(a < 0.9 for _, _, a in per_group), "of", len(per_group))
