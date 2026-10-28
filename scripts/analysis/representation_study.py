"""Which panel representation is DOMAIN-INVARIANT (train vs test cannot be told apart) and still DISCRIMINATIVE (hotspot vs normal, grouped CV)?  Label-free on test.

Representations of one rectified panel (80x48, per-image contrast-normalised):
  crop     the panel itself                              resid    panel - neighbour median
  hp       resid - gaussian(resid, 10)  (no gradients)   hp_n     hp / per-panel robust std        hp_pos   max(hp_n, 0)
All are down-sampled to 20x12 (area) and flattened; linear classifiers (logistic) so the comparison is about the representation, not model capacity.
domain AUC: train NORMAL panels vs test false-colour / test grey panels, grouped 5-fold by image (0.5 = indistinguishable);  hotspot AUROC: grouped 5-fold by strict group.
"""
import json
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

zt = np.load("data/cache/panel_cls/train_n.npz", allow_pickle=True); rt = json.loads(str(zt["rows"])); ze = np.load("data/cache/panel_cls/test_n.npz", allow_pickle=True); re_ = json.loads(str(ze["rows"]))
rng = np.random.default_rng(0); lab = np.array([r["label"] for r in rt]); hot = np.where(lab == 1)[0]; nor = rng.choice(np.where(lab == 0)[0], 4000, replace=False); ti = np.concatenate([hot, nor])
dom = np.array([r["domain"] for r in re_]); fi = rng.choice(np.where(dom == "false-colour")[0], 3000, replace=False); gi = rng.choice(np.where(dom == "grey")[0], 3000, replace=False)
def reps(C, X):
    C = C.astype(np.float32); X = X.astype(np.float32); R = C - X; HP = np.stack([r - cv2.GaussianBlur(r, (0, 0), 10) for r in R]); sd = np.maximum(1.4826 * np.median(np.abs(HP.reshape(len(HP), -1)), axis=1), 1.0)[:, None, None]; HN = HP / sd
    return {"crop": C, "resid": R, "hp": HP, "hp_n": HN, "hp_pos": np.maximum(HN, 0)}
def small(A): return np.stack([cv2.resize(a[6:-6, 5:-5], (12, 20), interpolation=cv2.INTER_AREA) for a in A]).reshape(len(A), -1)
Rt = reps(zt["crops"][ti], zt["ctx"][ti]); Rf = reps(ze["crops"][fi], ze["ctx"][fi]); Rg = reps(ze["crops"][gi], ze["ctx"][gi])
nT = len(ti); y_hot = lab[ti]; g_train = np.array([rt[i]["group"] for i in ti]); img_t = np.array([rt[i]["img"] for i in ti]); img_f = np.array([re_[i]["key"] for i in fi]); img_g = np.array([re_[i]["key"] for i in gi]); isn = y_hot == 0
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.05))
print(f"{'representation':10s} | domain AUC vs test false-colour | vs test grey | hotspot AUROC (grouped CV)")
for name in Rt:
    A = small(Rt[name]); F = small(Rf[name]); G = small(Rg[name]); out = []
    for D, im in ((F, img_f), (G, img_g)):
        X = np.concatenate([A[isn], D]); y = np.r_[np.zeros(isn.sum()), np.ones(len(D))]; grp = np.concatenate([img_t[isn], im])
        out.append(roc_auc_score(y, cross_val_predict(mk(), X, y, cv=GroupKFold(5), groups=grp, method="predict_proba")[:, 1]))
    P = cross_val_predict(mk(), A, y_hot, cv=GroupKFold(5), groups=g_train, method="predict_proba")[:, 1]
    print(f"{name:10s} | {out[0]:.3f} | {out[1]:.3f} | {roc_auc_score(y_hot, P):.3f}")
