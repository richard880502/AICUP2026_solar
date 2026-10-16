"""Low-capacity, physics-feature classifier: learn to CALIBRATE the local-anomaly rule instead of learning what hotspots look like.

Per panel (rectified, per-image contrast-normalised, panel minus neighbour median = resid; hp = resid minus heavy low-pass):
  absolute :  top40(hp) mean, p99(hp), max(hp), top40(resid) mean, blob area share, number of blobs, peak distance from the panel border, panel size
  array context (the part that absorbs the grey / false-colour difference):  rank percentile and robust z-score of top40(hp) among the panels of the SAME image, number of panels of the image with
              top40(hp) > 20, repetition = 3rd-highest correlation of the panel's hp with the other panels of the image (the same blob on many panels = systematic: junction box, glare)
No appearance, no image-level absolute brightness, no domain flag.  A shallow gradient-boosting model (depth 2) trained on TRAIN labels only with every strict site group weighted equally.

    python scripts/pipeline/rule_gbm.py --name rg1            -> outputs/predictions/panel_cls_rg1.npz (same format as panel_cls*, usable by analysis/proxy_eval.py)
"""
import argparse
import json

import cv2
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(npz, imgkey):
    z = np.load(npz, allow_pickle=True); rows = json.loads(str(z["rows"])); C = z["crops"].astype(np.float32); X = z["ctx"].astype(np.float32); R = C - X
    HP = np.stack([r - cv2.GaussianBlur(r, (0, 0), 10) for r in R]); inner = HP[:, 6:-6, 5:-5]; flat = inner.reshape(len(R), -1); rin = R[:, 6:-6, 5:-5].reshape(len(R), -1)
    top = np.sort(flat, 1)[:, -40:].mean(1); p99 = np.percentile(flat, 99, axis=1); mx = flat.max(1); rtop = np.sort(rin, 1)[:, -40:].mean(1)
    area = np.zeros(len(R)); nbl = np.zeros(len(R)); edge = np.zeros(len(R)); h, w = inner.shape[1:]
    for i in range(len(R)):
        m = (inner[i] > max(15.0, 0.5 * mx[i])).astype(np.uint8); area[i] = m.mean(); n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8); nbl[i] = n - 1
        y0, x0 = np.unravel_index(np.argmax(inner[i]), inner[i].shape); edge[i] = min(y0, h - 1 - y0, (x0), w - 1 - x0)
    size = np.array([r["size"] for r in rows]); img = np.array([r[imgkey] for r in rows]); n = len(rows)
    rank = np.zeros(n); zsc = np.zeros(n); nhot = np.zeros(n); rep = np.zeros(n)
    Z = (flat - flat.mean(1, keepdims=True)) / (flat.std(1, keepdims=True) + 1e-6)
    for im in np.unique(img):
        ii = np.where(img == im)[0]; t = top[ii]
        rank[ii] = (np.argsort(np.argsort(t)) + 1) / len(ii); med = np.median(t); mad = max(1.4826 * np.median(np.abs(t - med)), 1.0); zsc[ii] = (t - med) / mad; nhot[ii] = (t > 20).sum()
        if len(ii) >= 4:
            cc = (Z[ii] @ Z[ii].T) / Z.shape[1]; np.fill_diagonal(cc, -1); rep[ii] = np.sort(cc, 1)[:, -3]
    F = np.stack([top, p99, mx, rtop, area, nbl, edge, size, rank, zsc, nhot, rep], 1)
    return F, rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", default="rg1"); a = ap.parse_args()
    Ft, rt = features("data/cache/panel_cls/train_n.npz", "img"); Fe, re_ = features("data/cache/panel_cls/test_n.npz", "key"); y = np.array([r["label"] for r in rt]); g = np.array([r["group"] for r in rt])
    w = np.ones(len(y)); [w.__setitem__((g == k) & (y == 1), 1.0 / ((g == k) & (y == 1)).sum()) for k in set(g[y == 1])]; w[y == 1] *= (y == 0).sum() / w[y == 1].sum() * 0.1  # sites weigh equally; positives = 10 % of the weight
    names = ["top40", "p99", "max", "resid_top40", "blob_area", "n_blobs", "peak_edge_dist", "size", "img_rank", "img_z", "n_hot_in_img", "repetition"]
    mk = lambda: HistGradientBoostingClassifier(max_depth=2, max_iter=150, learning_rate=0.05, l2_regularization=5.0, min_samples_leaf=60)
    P = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Ft, y, g):
        if y[te].sum() == 0 or y[tr].sum() == 0: continue
        P[te] = mk().fit(Ft[tr], y[tr], sample_weight=w[tr]).predict_proba(Ft[te])[:, 1]
    m = P > 0; print(f"train grouped-CV AUROC (all panels with a scored fold): {roc_auc_score(y[m], P[m]):.3f}")
    model = mk().fit(Ft, y, sample_weight=w); p = model.predict_proba(Fe)[:, 1]
    from sklearn.inspection import permutation_importance
    pi = permutation_importance(model, Ft, y, n_repeats=3, random_state=0, scoring="roc_auc", sample_weight=w); print("permutation importance (AUROC drop):", {n: round(float(v), 3) for n, v in sorted(zip(names, pi.importances_mean), key=lambda t: -t[1])[:6]})
    np.savez_compressed(f"outputs/predictions/panel_cls_{a.name}.npz", p=p, rows=json.dumps(re_)); print("test p>=0.5:", int((p >= 0.5).sum()), "| saved", f"outputs/predictions/panel_cls_{a.name}.npz")


if __name__ == "__main__":
    main()
