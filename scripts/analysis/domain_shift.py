"""Where do train and test IR images differ?  Low-level statistics + DINOv3 UMAP + domain classifiers.

Groups: train (1046 grey) | test-grey (496 test images that were grey) | test-converted (200 test false-colour images turned grey by our inversion).
  1. per-image statistics of the non-black pixels (mean, p1, p99, std, number of distinct grey levels, black share, JPEG file size, ...)
  2. DINOv3-B image embeddings (mean patch token) -> UMAP coloured by group (+ a second UMAP of the hotspot-labelled train images)
  3. domain classifiers (logistic regression, 5-fold): train vs test-grey, train vs test-converted, test-grey vs test-converted -> AUC
     (AUC 0.5 = indistinguishable, 1.0 = trivially separable)

    python scripts/analysis/domain_shift.py
"""
import glob
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, "scripts/pipeline")
from dino_seg import Dino, to_input  # noqa: E402

from pvdefect.datasets.labelme import load_train  # noqa: E402

OUT = Path("outputs/experiments/domain"); OUT.mkdir(parents=True, exist_ok=True)


def stats(path):
    g = cv2.imread(path, 0); nz = g[g > 5].astype(np.float32); n = nz.size
    if n < 50: nz = g.astype(np.float32).ravel()
    h = np.bincount(g[g > 5].ravel(), minlength=256).astype(np.float32); p = h / max(h.sum(), 1)
    lap = cv2.Laplacian(g, cv2.CV_32F)
    return {"mean": nz.mean(), "p1": np.percentile(nz, 1), "p50": np.median(nz), "p99": np.percentile(nz, 99), "std": nz.std(), "levels": int((h > 0).sum()),
            "entropy": float(-(p[p > 0] * np.log2(p[p > 0])).sum()), "black": float((g <= 5).mean()), "noise": float(np.abs(lap)[g > 5].mean()) if n else 0.0, "kb": os.path.getsize(path) / 1024}


@torch.no_grad()
def embed(paths, dev, enc):
    out = []
    for b in range(0, len(paths), 16):
        ims = [cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB) for p in paths[b:b + 16]]; ims = [cv2.resize(i, (640, 512)) for i in ims]
        f = enc(to_input(ims, 1.0, dev)); out.append(f.mean((2, 3)).cpu().numpy())
    return np.concatenate(out)


def main():
    dev = "cuda:1"; cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    tr = sorted(glob.glob("data/raw/9_16_train_set/train/IR/image/*.jpg")); te = sorted(glob.glob("data/processed/test_ir_gray/test/IR/image/*.jpg"))
    te_conv = [p for p in te if f"test/IR/image/{os.path.basename(p)}" in cols]; te_grey = [p for p in te if p not in set(te_conv)]
    groups = {"train": tr, "test_grey": te_grey, "test_converted": te_conv}
    S = {g: [stats(p) for p in ps] for g, ps in groups.items()}; keys = list(S["train"][0])
    print("%-10s" % "stat" + "".join(f"{g:>34s}" for g in groups)); print(" " * 10 + "".join(f"{'median [p10, p90]':>34s}" for _ in groups))
    summ = {}
    for k in keys:
        row = "%-10s" % k
        for g in groups:
            v = np.array([s[k] for s in S[g]]); row += f"{np.median(v):>12.2f} [{np.percentile(v, 10):6.1f},{np.percentile(v, 90):7.1f}]   "; summ.setdefault(g, {})[k] = [float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90))]
        print(row)
    enc = Dino("/tmp2/richard/models/dinov3/dinov3-vitb16-pretrain-lvd1689m", dev); E = {g: embed(ps, dev, enc) for g, ps in groups.items()}
    X = np.concatenate([E[g] for g in groups]); lab = np.concatenate([[i] * len(E[g]) for i, g in enumerate(groups)]); Xs = StandardScaler().fit_transform(X)
    res = {}
    for a, b in (("train", "test_grey"), ("train", "test_converted"), ("test_grey", "test_converted")):
        m = np.isin(lab, [list(groups).index(a), list(groups).index(b)]); y = (lab[m] == list(groups).index(b)).astype(int)
        for name, F in (("DINOv3 嵌入", Xs[m]), ("低階統計", StandardScaler().fit_transform(np.array([[s[k] for k in keys] for g in (a, b) for s in S[g]])))):
            p = cross_val_predict(LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"), F, y, cv=5, method="decision_function"); res[f"{a} vs {b} / {name}"] = float(roc_auc_score(y, p))
    print("\n領域分類器 AUC（0.5 = 分不開，1.0 = 輕易分開）"); [print(f"  {k:50s} {v:.3f}") for k, v in res.items()]
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, umap
    Z = umap.UMAP(n_neighbors=20, min_dist=0.2, random_state=0).fit_transform(Xs); colr = {"train": "#4c78a8", "test_grey": "#f58518", "test_converted": "#e45756"}
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for i, g in enumerate(groups): ax[0].scatter(*Z[lab == i].T, s=7, c=colr[g], label=f"{g} ({(lab == i).sum()})", alpha=.7)
    ax[0].legend(); ax[0].set_title("DINOv3 image embeddings (UMAP): train / test originally grey / test converted from false colour")
    hot = set(s.sample_id for s in load_train("data/raw/9_16_train_set/train", "IR") if any(sh.label == "hotspot" for sh in s.shapes)); isH = np.array([os.path.basename(p)[:-4] in hot for p in tr])
    zt = Z[lab == 0]; ax[1].scatter(*zt[~isH].T, s=7, c="#bbbbbb", label="train: no hotspot"); ax[1].scatter(*zt[isH].T, s=9, c="#4c78a8", label="train: has hotspot")
    ax[1].scatter(*Z[lab == 1].T, s=7, c=colr["test_grey"], alpha=.5, label="test_grey"); ax[1].scatter(*Z[lab == 2].T, s=7, c=colr["test_converted"], alpha=.5, label="test_converted"); ax[1].legend(); ax[1].set_title("same UMAP: train with / without hotspot, and test")
    plt.tight_layout(); plt.savefig(OUT / "umap_images.png", dpi=110)
    fig, ax = plt.subplots(2, 3, figsize=(15, 7));
    for a_, k in zip(ax.ravel(), ("mean", "p99", "std", "levels", "black", "kb")):
        for g in groups: a_.hist([s[k] for s in S[g]], bins=30, alpha=.55, density=True, label=g, color=colr[g])
        a_.set_title(k); a_.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "stats_hist.png", dpi=110)
    json.dump({"stats": summ, "domain_auc": res}, open(OUT / "domain_shift.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
