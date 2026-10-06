"""Two label-free-of-leakage experiments for the relative-thermal hotspot classifier, scored out-of-fold under
strict scene groups (near-duplicate clusters at --group-thr):

 (1) learning curve: train on a fraction of the TRAINING scene groups of each fold -> is scene count the bottleneck?
 (2) synthetic heat: for TRAIN-fold images only, add a simulated hot region to randomly chosen normal panels
     (whole panel / upper half / local blob; strength sampled from the real hotspot panels' relative heat), label it
     hotspot, recompute the image-relative features. Synthetic rows never enter the held-out fold.

    python scripts/hotspot_curve_synth.py
"""
import argparse

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from pvdefect.datasets.labelme import load_train
from pvdefect.datasets.near_dup import thumbnail_vec
from pvdefect.inference.hotspot_clf import load_gray01, thermal_features

DIFF = 9  # index of diff_vs_median in FEATURES


def clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=0)


def heat(gray, poly, amp, kind, rng):
    m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    if len(ys) == 0: return gray
    w = m.astype(np.float32)
    if kind == "top":
        t = (ys - ys.min()) / max(ys.max() - ys.min(), 1); w[ys, xs] = np.clip(1.6 - 2.2 * t, 0, 1)
    elif kind == "blob":
        cy, cx = rng.choice(ys), rng.choice(xs); r = max(np.sqrt(len(ys)) * 0.3, 2)
        w[ys, xs] = np.exp(-(((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * r * r)))
    return np.clip(gray + amp * w, 0, 1)


def metrics(y, p):
    best = max(2 * ((p >= t) & (y == 1)).sum() / max((p >= t).sum() + y.sum(), 1) for t in np.linspace(0.05, 0.95, 37))
    return roc_auc_score(y, p), average_precision_score(y, p), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--group-thr", type=float, default=0.85)
    ap.add_argument("--synth-per-image", type=int, default=3)
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    samples = load_train(a.train_root, "IR")
    V = np.stack([thumbnail_vec(s.image_path) for s in samples])
    gi = connected_components(csr_matrix((V @ V.T) >= a.group_thr), directed=False)[1]
    X, Y, G = [], [], []
    imgs = {}
    for si, s in enumerate(samples):
        g = load_gray01(s.image_path); polys = [sh.points for sh in s.shapes]; F = thermal_features(g, polys)
        med = np.median([Polygon(p).area for p in polys]); keep = []
        for k, (sh, f, p) in enumerate(zip(s.shapes, F, polys)):
            if sh.label == "hotspot" and Polygon(p).area < 0.5 * med: continue
            X.append(f); Y.append(int(sh.label == "hotspot")); G.append(gi[si]); keep.append(k)
        imgs[si] = (g, polys, [s.shapes[k].label for k in range(len(s.shapes))])
    X, Y, G = np.array(X), np.array(Y), np.array(G)
    real_amp = X[Y == 1, DIFF]; print(f"real rows {len(Y)} | hotspot {Y.sum()} | scene groups {G.max()+1} | real hotspot rel. heat p10/50/90: {np.percentile(real_amp,[10,50,90]).round(3)}", flush=True)

    # synthetic rows: per source image, remember its group so they only join training folds
    SX, SG = [], []
    for si, (g, polys, labels) in imgs.items():
        normal = [i for i, l in enumerate(labels) if l == "solar_panel"]
        if len(normal) < 3: continue
        for _ in range(a.synth_per_image):
            i = int(rng.choice(normal)); kind = rng.choice(["whole", "top", "blob"]); amp = rng.uniform(0.05, 0.25)  # positive heat only (real mean-heat of hotspot panels is small and often <=0, so patterns matter)
            g2 = heat(g, polys[i], amp, kind, rng)
            SX.append(thermal_features(g2, polys)[i]); SG.append(gi[si])
    SX, SG = np.array(SX), np.array(SG); print(f"synthetic positives: {len(SX)}", flush=True)

    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, Y, G))
    def run(frac=1.0, synth=False, seed=0):
        r = np.random.default_rng(seed); oof = np.zeros(len(Y))
        for tr, va in folds:
            tg = np.unique(G[tr]); use = set(r.choice(tg, max(int(len(tg) * frac), 2), replace=False))
            m = np.isin(G[tr], list(use)); Xt, Yt = X[tr][m], Y[tr][m]
            keep = (Yt == 1) | (r.random(len(Yt)) < 0.3); Xt, Yt = Xt[keep], Yt[keep]  # subsample negatives: ~3x faster, class_weight balances
            if synth:
                sm = np.isin(SG, list(use)) & ~np.isin(SG, G[va]); Xt = np.vstack([Xt, SX[sm]]); Yt = np.concatenate([Yt, np.ones(sm.sum(), int)])
            oof[va] = clf().fit(Xt, Yt).predict_proba(X[va])[:, 1]
        return metrics(Y, oof)

    print("\n(1) learning curve: fraction of training SCENE groups used (real data only), 1 seed")
    for f in (0.25, 0.5, 1.0):
        r = np.mean([run(f, False, s) for s in range(1)], axis=0); print(f"   {f:4.0%}: AUC {r[0]:.3f} | AP {r[1]:.3f} | best F1 {r[2]:.3f}", flush=True)
    print("\n(2) synthetic heat (training folds only), 1 seed")
    for f in (1.0, 0.5):
        b = np.mean([run(f, False, s) for s in range(1)], axis=0); s_ = np.mean([run(f, True, s) for s in range(1)], axis=0)
        print(f"   scenes {f:4.0%}: real only  AUC {b[0]:.3f} AP {b[1]:.3f} F1 {b[2]:.3f}\n               + synthetic AUC {s_[0]:.3f} AP {s_[1]:.3f} F1 {s_[2]:.3f}  (delta F1 {s_[2]-b[2]:+.3f}, delta AP {s_[1]-b[1]:+.3f})", flush=True)


if __name__ == "__main__":
    main()
