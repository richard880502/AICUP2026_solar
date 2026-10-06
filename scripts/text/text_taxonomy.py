"""Root-cause taxonomy from ALL training reasons + an offline check of "free writing vs fixed vs category" (BERTScore proxy).

Per class, the TRAIN-fold reasons (folds != val) are clustered (average linkage on 1 - BERTScore-F1) into k categories, each with a
medoid sentence. On the held-out fold's real reasons we report the expected BERTScore-F1 of:
  fixed        one medoid sentence for the class (k=1)
  category*    ORACLE: each reason scored against its best category medoid (upper bound for any category classifier)
  qwen_zs      Qwen3-VL zero-shot sentences from data/cache/vlm_text_eval/zeroshot.jsonl (on the items that were generated)
Not an official score: bert-base-chinese, unrescaled. If the oracle gain over `fixed` is small, a category classifier cannot help.

    OMP_NUM_THREADS=3 HF_HOME=/tmp2/richard/hf_cache python scripts/text/text_taxonomy.py
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from bert_score import BERTScorer
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from pvdefect.datasets.labelme import DEFECT_OF, load_train

NAME = {"crack": "EO crack", "hotspot": "IR hotspot"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 8, 12])
    ap.add_argument("--zs", default="data/cache/vlm_text_eval/zeroshot.jsonl")
    ap.add_argument("--out", default="data/processed/root_cause_taxonomy.json")
    a = ap.parse_args()
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    scorer = BERTScorer(lang="zh", rescale_with_baseline=False, device="cpu")
    f1 = lambda c, r: scorer.score(c, r, batch_size=64)[2].numpy()
    zs = {}
    if Path(a.zs).exists():
        for l in Path(a.zs).read_text(encoding="utf-8").splitlines():
            r = json.loads(l); zs[r["id"]] = r["text"]
    out = {}
    for mod, label in DEFECT_OF.items():
        tr, va, va_items = Counter(), Counter(), []
        for s in load_train(a.train_root, mod):
            for k, sh in enumerate(s.shapes):
                if sh.label == label and sh.reason:
                    if fold_of[s.sample_id] == a.val_fold:
                        va[sh.reason] += 1; va_items.append((f"{s.sample_id}_{mod}_{k}", sh.reason))
                    else:
                        tr[sh.reason] += 1
        cs = sorted(tr); w = np.array([tr[c] for c in cs], float); n = len(cs)
        M = f1([c for c in cs for _ in cs], [r for _ in cs for r in cs]).reshape(n, n); M = (M + M.T) / 2
        D = 1 - M; np.fill_diagonal(D, 0); Z = linkage(squareform(D, checks=False), "average")
        vs = sorted(va); vw = np.array([va[r] for r in vs], float)
        print(f"\n[{NAME[label]}] train {int(w.sum())} reasons ({n} distinct) | held-out {int(vw.sum())} reasons ({len(vs)} distinct)")
        out[label] = {}
        for k in a.ks:
            lab = fcluster(Z, k, "maxclust"); meds = []
            for c in np.unique(lab):
                idx = np.nonzero(lab == c)[0]; meds.append((cs[idx[np.argmax((M[np.ix_(idx, idx)] * w[idx]).sum(1) / 1.0)]], int(w[idx].sum())))
            sc = f1([m for m, _ in meds for _ in vs], [r for _ in meds for r in vs]).reshape(len(meds), len(vs))
            fixed = (sc[int(np.argmax([cnt for _, cnt in meds]))] * vw).sum() / vw.sum() if k == 1 else None
            best = (sc.max(0) * vw).sum() / vw.sum()   # oracle: best medoid per held-out reason
            largest = (sc[int(np.argmax([cnt for _, cnt in meds]))] * vw).sum() / vw.sum()  # always the biggest category
            print(f"  k={k:2d}: oracle best-category F1 {best:.4f} | always-biggest-category F1 {largest:.4f} | categories (size): {sorted([c for _, c in meds], reverse=True)[:8]}")
            out[label][k] = [{"medoid": m, "n_train": c} for m, c in meds]
        # Qwen zero-shot on the generated held-out items
        got = [(i, r) for i, r in va_items if i in zs and zs[i].strip()]
        if got:
            q = f1([zs[i] for i, _ in got], [r for _, r in got]); k1 = out[label][1][0]["medoid"] if 1 in out[label] else None
            fx = f1([k1] * len(got), [r for _, r in got])
            d = q - fx; rng = np.random.default_rng(0); bs = np.sort([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
            print(f"  Qwen zero-shot vs fixed sentence on the same {len(got)} held-out boxes: qwen {q.mean():.4f} | fixed {fx.mean():.4f} | diff {d.mean():+.4f} [95% CI {bs[50]:+.4f}, {bs[1949]:+.4f}] | qwen better on {np.mean(d > 0):.0%} of boxes")
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print("\nsaved", a.out)


if __name__ == "__main__":
    main()
