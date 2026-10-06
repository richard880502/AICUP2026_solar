"""Non-VLM root-cause text baseline: pick one canonical sentence per defect class.

Measures, with BERTScore-F1 (lang=zh -> bert-base-chinese; a PROXY - the organisers' model/settings
are not published yet), how much text score a fixed sentence earns *if its box is matched*:
sentences are chosen on the training folds and scored against the held-out fold's real reasons.

    HF_HOME=/tmp2/richard/hf_cache python scripts/text/text_baseline.py --val-fold 1
Writes data/processed/reason_baseline.json (sentences chosen on ALL labelled data) for predict_test.py.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from bert_score import BERTScorer

from pvdefect.datasets.labelme import DEFECT_OF, load_train


def f1_matrix(scorer, cands: list[str], refs: list[str]) -> np.ndarray:
    pairs_c = [c for c in cands for _ in refs]
    pairs_r = [r for _ in cands for r in refs]
    _, _, f1 = scorer.score(pairs_c, pairs_r, batch_size=64)
    return f1.reshape(len(cands), len(refs)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--out", default="data/processed/reason_baseline.json")
    a = ap.parse_args()

    sp = json.loads(Path(a.splits).read_text())
    fold_of = dict(zip(sp["ids"], sp["fold"]))
    scorer = BERTScorer(lang="zh", rescale_with_baseline=False, device="cpu")

    chosen = {}
    for mod, label in DEFECT_OF.items():
        tr, va = Counter(), Counter()
        for s in load_train(a.train_root, mod):
            for sh in s.shapes:
                if sh.label == label and sh.reason:
                    (va if fold_of[s.sample_id] == a.val_fold else tr)[sh.reason] += 1
        cands = sorted(tr)
        w_tr = np.array([tr[c] for c in cands], float)
        w_va_refs = sorted(va)
        w_va = np.array([va[r] for r in w_va_refs], float)

        m_tr = f1_matrix(scorer, cands, cands)  # cand x train-ref
        m_va = f1_matrix(scorer, cands, w_va_refs)  # cand x val-ref
        score_on_val = (m_va * w_va).sum(1) / w_va.sum()  # expected F1 of each candidate on held-out refs
        mode_i = int(np.argmax(w_tr))
        medoid_i = int(np.argmax((m_tr * w_tr).sum(1)))  # best average similarity to the train references
        print(f"\n[{mod}/{label}] train {int(w_tr.sum())} reasons ({len(cands)} distinct) | held-out fold {a.val_fold}: {int(w_va.sum())} reasons ({len(va)} distinct)")
        print(f"  mode sentence    (x{int(w_tr[mode_i])}) -> held-out F1 {score_on_val[mode_i]:.4f}   {cands[mode_i]}")
        print(f"  medoid sentence  (x{int(w_tr[medoid_i])}) -> held-out F1 {score_on_val[medoid_i]:.4f}   {cands[medoid_i]}")
        print(f"  random candidate (mean)       -> held-out F1 {score_on_val.mean():.4f}")
        print(f"  best fixed sentence in hindsight (upper bound for a single sentence) -> {score_on_val.max():.4f}")

        # final choice for submission: medoid over ALL labelled reasons
        allc = Counter()
        for s in load_train(a.train_root, mod):
            for sh in s.shapes:
                if sh.label == label and sh.reason:
                    allc[sh.reason] += 1
        ac = sorted(allc)
        w = np.array([allc[c] for c in ac], float)
        chosen[label] = ac[int(np.argmax((f1_matrix(scorer, ac, ac) * w).sum(1)))]

    Path(a.out).write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\nwrote", a.out, "->", chosen)


if __name__ == "__main__":
    main()
