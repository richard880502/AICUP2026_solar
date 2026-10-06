"""Build leakage-free group folds over the labelled training pairs.

Groups = connected components of "EO thumbnails similar OR IR thumbnails similar"
(near-duplicate frames of the same panel array). Folds are stratified on which
defect types a pair contains. EO and IR of one id always land in the same fold.

    python scripts/pipeline/make_splits.py --train-root data/raw/9_16_train_set/train
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from pvdefect.datasets.labelme import load_train
from pvdefect.datasets.near_dup import thumbnail_vec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--out", default="data/processed/splits.json")
    ap.add_argument("--thr", type=float, default=0.95)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    eo, ir = load_train(a.train_root, "EO"), load_train(a.train_root, "IR")
    ids = [s.sample_id for s in eo]
    assert ids == [s.sample_id for s in ir], "EO/IR ids differ"

    adj = None
    for ss in (eo, ir):
        v = np.stack([thumbnail_vec(s.image_path) for s in ss])
        m = (v @ v.T) >= a.thr
        adj = m if adj is None else adj | m
    _, group = connected_components(csr_matrix(adj), directed=False)

    has_crack = np.array([any(x.label == "crack" for x in s.shapes) for s in eo])
    has_hot = np.array([any(x.label == "hotspot" for x in s.shapes) for s in ir])
    strat = 2 * has_crack + has_hot

    fold_of = np.empty(len(ids), int)
    sgkf = StratifiedGroupKFold(n_splits=a.folds, shuffle=True, random_state=a.seed)
    for k, (_, va) in enumerate(sgkf.split(np.zeros(len(ids)), strat, group)):
        fold_of[va] = k

    for k in range(a.folds):  # no group straddles folds
        assert not set(group[fold_of == k]) & set(group[fold_of != k])

    out = {
        "thr": a.thr, "seed": a.seed, "n_groups": int(group.max() + 1),
        "ids": ids, "group": group.tolist(), "fold": fold_of.tolist(),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(f"{len(ids)} pairs, {out['n_groups']} groups -> {a.out}")
    for k in range(a.folds):
        m = fold_of == k
        print(f" fold {k}: {m.sum():4d} pairs  crack-imgs {has_crack[m].sum():3d}  hotspot-imgs {has_hot[m].sum():3d}")


if __name__ == "__main__":
    main()
