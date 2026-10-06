"""Can panel-level hotspot be predicted from scene-independent *relative thermal* features?

Idea: a hotspot panel (panel-sized hotspot polygon, ~54% of IR hotspots) is hotter than its neighbours in the same image.
Features are computed per polygon from the grayscale IR image and normalised against the OTHER panels of that image
(z-score of mean, rank, hot-pixel fraction vs the image's own percentiles, within-panel contrast, relative area).
Evaluated with out-of-fold predictions under near-duplicate-scene groups of different strictness. Position features are
added only in variant B to measure how much a position shortcut would inflate the score.

    python scripts/hotspot_panel_clf.py
"""
import argparse

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from shapely.geometry import Polygon

from pvdefect.datasets.labelme import load_train
from pvdefect.datasets.near_dup import thumbnail_vec


def poly_mask(shape, pts):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def image_rows(sample, panel_size_frac=0.5):
    g = cv2.imread(str(sample.image_path), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    H, W = g.shape
    lo, hi = np.percentile(g, [1, 99]); g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
    p90, p95 = np.percentile(g, [90, 95])
    polys = [(sh.label, sh.points) for sh in sample.shapes]
    areas = np.array([Polygon(p).area for _, p in polys])
    pan_med = np.median([a for (l, _), a in zip(polys, areas) if l == "solar_panel"] or [1.0])
    stats = []
    for (_, p), a in zip(polys, areas):
        m = poly_mask(g.shape, p)
        v = g[m] if m.any() else np.array([0.0])
        stats.append([v.mean(), v.std(), np.percentile(v, 90), v.max(), (v > p95).mean(), (v > p90).mean(), a / pan_med])
    S = np.array(stats); means = S[:, 0]
    rows = []
    for i, (label, p) in enumerate(polys):
        if label == "hotspot" and areas[i] < panel_size_frac * pan_med:
            continue  # small local hotspot: a different object, not a panel-level label
        others = np.delete(means, i)
        z = (means[i] - np.median(others)) / (others.std() + 1e-3) if len(others) else 0.0
        rank = (others < means[i]).mean() if len(others) else 0.5
        cx, cy = p.mean(0)
        rows.append(dict(y=int(label == "hotspot"), intens=[*S[i], z, rank, means[i] - np.median(others) if len(others) else 0.0, len(polys)],
                         pos=[cx / W, cy / H]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    a = ap.parse_args()
    samples = load_train(a.train_root, "IR")
    V = np.stack([thumbnail_vec(s.image_path) for s in samples]); S = V @ V.T
    X, P, Y, G = [], [], [], {t: [] for t in (0.95, 0.85)}
    clusters = {t: connected_components(csr_matrix(S >= t), directed=False)[1] for t in G}
    for si, s in enumerate(samples):
        for r in image_rows(s):
            X.append(r["intens"]); P.append(r["pos"]); Y.append(r["y"])
            for t in G: G[t].append(clusters[t][si])
    X, P, Y = np.array(X), np.array(P), np.array(Y); print(f"panel-level rows: {len(Y)}, hotspot-labelled: {int(Y.sum())} ({Y.mean():.2%})")
    for t in G:
        G[t] = np.array(G[t])
        for name, F in (("A relative-thermal only", X), ("B + position (shortcut check)", np.hstack([X, P]))):
            oof = np.zeros(len(Y))
            for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(F, Y, G[t]):
                oof[va] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=0).fit(F[tr], Y[tr]).predict_proba(F[va])[:, 1]
            order = np.argsort(-oof); best_f1 = 0.0
            for thr in np.linspace(0.05, 0.95, 19):
                tp = ((oof >= thr) & (Y == 1)).sum(); pr = (oof >= thr).sum(); f1 = 2 * tp / max(pr + Y.sum(), 1); best_f1 = max(best_f1, f1)
            print(f"  groups@{t}: {name:30s} AUC {roc_auc_score(Y, oof):.3f} | AP {average_precision_score(Y, oof):.3f} | best F1 over thresholds {best_f1:.3f}  ({G[t].max()+1} groups)")


if __name__ == "__main__":
    main()
