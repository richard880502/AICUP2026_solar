"""Can a deterministic rule reproduce the Claude judgments?  Features (model votes, classifier scores, repetition score, size, domain, simple crop statistics) -> P(score >= 2).

Evaluation set = pool tiles that were actually viewed (first 240 + votes >= 4); target = first-pass score >= 2.  Grouped 5-fold CV by test image.  Reports AUC / best-F1 / agreement,
the agreement of simple baselines (votes >= k), and what a submission built from the model's own top-746 would share with the real #29.
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, "scripts/analysis")
from vlm_retest import first_pass, viewed  # noqa: E402

pool = json.load(open("data/cache/vlm/pool_order.json")); J = first_pass(); v = viewed(pool); vm = np.load("data/cache/vlm/votes_matrix.npy"); rep = json.load(open("data/cache/vlm/repeat.json"))
z = np.load("data/cache/panel_cls/test_n.npz", allow_pickle=True); C = z["crops"].astype(np.float32); X = z["ctx"].astype(np.float32); rows = json.loads(str(z["rows"]))
import cv2
R = C - X
def feats(n):
    p = pool[n]; i = p["i"]; r = R[i]; inner = r[8:-8, 6:-6]; c = C[i]; x = X[i]; lp = r - cv2.GaussianBlur(r, (0, 0), 10)
    return list(vm[i].astype(float)) + [p["pc1"], p["pc2"], p["votes"], rep[str(n)][0], rows[i]["size"], float(p["domain"] == "false-colour"), inner.max(), np.percentile(inner, 99), inner.std(), lp.max(), np.percentile(lp, 99), (lp > 20).mean(), (lp > 35).mean(), c.mean(), c.std(), (inner > 25).mean(), (inner > 45).mean()]
F = np.array([feats(n) for n in v]); y = np.array([J.get(n, 0) >= 2 for n in v]).astype(int); g = np.array([pool[n]["key"] for n in v])
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
print(f"viewed pool tiles {len(v)}, judged >=2: {y.sum()} ({y.mean():.0%})")
for name, mk in (("logistic", lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.3))), ("grad-boost", lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05))):
    P = np.zeros(len(v))
    for tr, te in GroupKFold(5).split(F, y, g): P[te] = mk().fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
    thr = max(np.linspace(0.1, 0.9, 33), key=lambda t: f1_score(y, P >= t)); pr = P >= thr
    print(f"{name:10s}: AUC {roc_auc_score(y, P):.3f} | best-F1 {f1_score(y, pr):.3f} at p>={thr:.2f} | agreement {(pr == y).mean():.3f} | flagged {pr.sum()} vs {y.sum()} | precision {(pr & (y == 1)).sum() / max(pr.sum(), 1):.2f} recall {(pr & (y == 1)).sum() / y.sum():.2f}")
    if name == "grad-boost": Pgb = P
votes = np.array([pool[n]["votes"] for n in v])
for k in (4, 5, 6, 7, 8):
    pr = votes >= k; print(f"baseline votes>={k}: F1 {f1_score(y, pr):.3f}, flagged {pr.sum()}, precision {(pr & (y == 1)).sum() / max(pr.sum(), 1):.2f} recall {(pr & (y == 1)).sum() / y.sum():.2f}")
order = np.argsort(-Pgb)[:int(y.sum())]; print(f"model top-{len(order)} overlaps the real judged set: {y[order].sum()} ({y[order].mean():.0%})")
