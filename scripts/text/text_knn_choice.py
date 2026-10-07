"""Does the IMAGE carry root-cause information? Offline test of "pick a category medoid sentence by visual nearest neighbours".

For each held-out box (fold --val-fold of splits.json) the k_nn nearest TRAIN crops of the same class (CLIP cosine) vote: the category
medoid sentence (from the taxonomy json, k categories) with the highest mean BERTScore-F1 against those neighbours' real reasons is chosen.
Reported next to: fixed (largest category), oracle (best medoid per box = upper bound for any classifier). BERTScore = bert-base-chinese
unrescaled proxy, not the official F1_TEXT. If the visual choice does not beat `fixed`, a VLM choosing categories has no signal to use either.

    OMP_NUM_THREADS=3 python scripts/text/text_knn_choice.py --taxonomy data/processed/root_cause_taxonomy.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from bert_score import BERTScorer

from pvdefect.datasets.labelme import DEFECT_OF, load_train
from pvdefect.models.vlm.rootcause import ClipEmbedder
from pvdefect.preprocessing.build_rois import build_roi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--taxonomy", default="data/processed/root_cause_taxonomy.json")
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 5, 8, 12])
    ap.add_argument("--knn", type=int, nargs="+", default=[5, 15, 40])
    ap.add_argument("--out", default="outputs/experiments/text/text_knn_choice.json")
    a = ap.parse_args()
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    tax = json.loads(Path(a.taxonomy).read_text(encoding="utf-8")); scorer = BERTScorer(lang="zh", rescale_with_baseline=False, device="cpu")
    f1 = lambda c, r: scorer.score(c, r, batch_size=64)[2].numpy()
    emb = ClipEmbedder(); res = {}
    for mod, label in DEFECT_OF.items():
        items = []
        for s in load_train(a.train_root, mod):
            img = None
            for sh in s.shapes:
                if sh.label == label and sh.reason:
                    if img is None: img = cv2.cvtColor(cv2.imread(str(s.image_path)), cv2.COLOR_BGR2RGB)
                    items.append((fold_of[s.sample_id] == a.val_fold, build_roi(img, sh.points, crop_side=224, global_side=32).crop, sh.reason))
        E = emb([c for _, c, _ in items]); isval = np.array([v for v, _, _ in items]); reasons = [r for _, _, r in items]
        tr, va = np.nonzero(~isval)[0], np.nonzero(isval)[0]; S = E[va] @ E[tr].T
        print(f"\n[{label}] train {len(tr)} | held-out {len(va)} boxes", flush=True); res[label] = {}
        for k in a.ks:
            meds = [m["medoid"] for m in tax[label][str(k)]]; big = int(np.argmax([m["n_train"] for m in tax[label][str(k)]]))
            ur = sorted(set(reasons)); col = {r: i for i, r in enumerate(ur)}
            M = f1([m for m in meds for _ in ur], [r for _ in meds for r in ur]).reshape(len(meds), len(ur))  # medoid x reason
            tcol = np.array([col[reasons[i]] for i in tr]); vcol = np.array([col[reasons[i]] for i in va])
            truth = M[:, vcol]  # (medoid, held-out box)
            row = {"fixed_largest": float(truth[big].mean()), "oracle": float(truth.max(0).mean()), "knn": {}}
            for kn in a.knn:
                nb = np.argsort(-S, axis=1)[:, :kn]  # neighbours per held-out box
                pick = np.array([int(np.argmax(M[:, tcol[n]].mean(1))) for n in nb])
                row["knn"][kn] = float(truth[pick, np.arange(len(va))].mean())
            res[label][k] = row
            print(f"  k={k:2d}: fixed {row['fixed_largest']:.4f} | oracle {row['oracle']:.4f} | visual kNN " + " ".join(f"n={kn}: {v:.4f}" for kn, v in row["knn"].items()), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
