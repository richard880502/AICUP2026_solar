"""Strict-group evaluation of the panel-ROI hotspot classifier (features from scripts/pipeline/panel_roi.py).

5 strict scene folds; train on the other folds' clean + jittered crops, test on the held-out fold's clean crops and jittered crops
(jitter = imperfect predicted panels). Reports AUC, best-F1 and AP for mode raw (A) and rel (B), next to a size-only baseline.

    python scripts/analysis/roi_hotspot_eval.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler


def best_f1(y, s):
    p, r, _ = precision_recall_curve(y, s); return float((2 * p * r / np.maximum(p + r, 1e-9)).max())


def run(name, X, d):
    y, fold, jit = d["y"], d["fold"], d["jitter"]; s = np.zeros(len(y))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k; sc = StandardScaler().fit(X[tr])
        s[te] = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr]).decision_function(sc.transform(X[te]))
    out = {}
    for tag, m in (("clean", ~jit), ("jitter", jit)):
        out[tag] = {"auc": float(roc_auc_score(y[m], s[m])), "ap": float(average_precision_score(y[m], s[m])), "best_f1": best_f1(y[m], s[m])}
    print(f"{name:16s} clean AUC {out['clean']['auc']:.3f} AP {out['clean']['ap']:.3f} F1 {out['clean']['best_f1']:.3f} | jitter AUC {out['jitter']['auc']:.3f} AP {out['jitter']['ap']:.3f} F1 {out['jitter']['best_f1']:.3f}", flush=True)
    return out


def main():
    res = {}
    for mode in ("raw", "rel"):
        d = dict(np.load(f"outputs/checkpoints/roi_feats_{mode}.npz", allow_pickle=True)); X = d["feats"].astype(np.float32)
        print(f"[{mode}] {len(X)} crops, {int(d['y'].sum())} hotspot, {int(d['y'][~d['jitter']].sum())} clean hotspot")
        res[mode] = run(f"ROI {mode}", X, d)
        if mode == "raw": res["size_only"] = run("size only", np.log(d["area"] + 1)[:, None] ** np.array([1, 2])[None], d)
    Path("outputs/experiments/roi_hotspot_eval.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
