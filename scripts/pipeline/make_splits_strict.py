"""Stricter scene-group folds without the chaining problem of connected components.

Near-duplicate clustering by connected components at a low similarity threshold collapses into one giant cluster (68% of the data
at 0.75). Average-linkage agglomerative clustering on 1 - max(corr_EO, corr_IR) cannot chain, so it yields K balanced scene groups.
For each K we report how far held-out images are from the training images (median nearest-neighbour correlation of the IR
thumbnails; the real test set is 0.66 away from train, the old folds ~0.79-0.85) and how balanced the defect counts are.

    python scripts/pipeline/make_splits_strict.py --k 40
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.model_selection import StratifiedGroupKFold

from pvdefect.datasets.labelme import load_train
from pvdefect.datasets.near_dup import thumbnail_vec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--k", type=int, default=None, help="write splits for this number of scene groups (default: only report)")
    ap.add_argument("--out", default="data/processed/splits_strict.json")
    a = ap.parse_args()
    eo, ir = load_train(a.train_root, "EO"), load_train(a.train_root, "IR")
    VE = np.stack([thumbnail_vec(s.image_path) for s in eo]); VI = np.stack([thumbnail_vec(s.image_path) for s in ir])
    SE, SI = VE @ VE.T, VI @ VI.T; S = np.maximum(SE, SI); D = np.clip(1 - S, 0, None); np.fill_diagonal(D, 0)
    Z = linkage(squareform((D + D.T) / 2, checks=False), "average")
    has_c = np.array([any(x.label == "crack" for x in s.shapes) for s in eo]); has_h = np.array([any(x.label == "hotspot" for x in s.shapes) for s in ir])
    strat = 2 * has_c + has_h
    print("K scene groups | largest group | held-out->train NN corr (IR) mean [min..max over folds] | crack imgs/fold | hotspot imgs/fold")
    for K in ([a.k] if a.k else [255, 120, 60, 40, 25, 15]):
        g = fcluster(Z, K, "maxclust") - 1; sizes = np.bincount(g)
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(g)), strat, g))
        med = [np.median((VI[va] @ VI[tr].T).max(1)) for tr, va in folds]
        print(f"{K:4d} | {sizes.max()/len(g):5.1%} | {np.mean(med):.3f} [{min(med):.3f}..{max(med):.3f}] | {[int(has_c[va].sum()) for _, va in folds]} | {[int(has_h[va].sum()) for _, va in folds]}")
        if a.k:
            fold_of = np.empty(len(g), int)
            for k, (_, va) in enumerate(folds): fold_of[va] = k
            Path(a.out).write_text(json.dumps({"method": "average-linkage on 1-max(corrEO,corrIR)", "k": K, "ids": [s.sample_id for s in eo], "group": g.tolist(), "fold": fold_of.tolist()}))
            print("saved", a.out)


if __name__ == "__main__":
    main()
