"""Label-free within-image anomaly score on AnyThermal features: a panel is a hotspot candidate if its feature is far from the OTHER panels of the same image.
score_knn  = mean cosine distance to its k nearest panels of the same image (k = 5)   score_med = cosine distance to the median feature of the image's panels
Combined with the model-vote consensus like rule_candidate.py.  Evaluation only (proxy_eval-style): AUROC vs the Claude judgments, overlap with #29, grey share.  Writes
outputs/predictions/panel_cls_at_intra_{knn,med}.npz.      python scripts/analysis/anythermal_intra.py --device cuda:0
"""
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
from anythermal_probe import embed  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--k", type=int, default=5); a = ap.parse_args()
    ze = np.load("data/cache/panel_cls/test_n.npz", allow_pickle=True); rows = json.loads(str(ze["rows"])); E = embed(ze["crops"], a.device); by = {}
    for i, r in enumerate(rows): by.setdefault(r["key"], []).append(i)
    knn = np.zeros(len(rows)); med = np.zeros(len(rows))
    for k, ii in by.items():
        ii = np.array(ii); X = E[ii]
        if len(ii) < 3: continue
        S = X @ X.T; np.fill_diagonal(S, -np.inf); kk = min(a.k, len(ii) - 1); knn[ii] = 1 - np.sort(S, 1)[:, -kk:].mean(1)
        m = np.median(X, 0); m /= np.linalg.norm(m); med[ii] = 1 - X @ m
    for nm, s in (("knn", knn), ("med", med)): np.savez_compressed(f"outputs/predictions/panel_cls_at_intra_{nm}.npz", p=s, rows=json.dumps(rows))
    votes = np.load("data/cache/vlm/votes_matrix.npy").sum(1).astype(float)
    np.savez_compressed("outputs/predictions/panel_cls_at_intra_votes.npz", p=votes * (knn > np.percentile(knn, 70)) + 1e-3 * knn, rows=json.dumps(rows)); print("saved")


if __name__ == "__main__":
    main()
