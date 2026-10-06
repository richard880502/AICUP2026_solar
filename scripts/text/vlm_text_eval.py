"""Offline text comparison on held-out GT anomaly boxes (the "matched box" case):

  fixed        one BERTScore-medoid sentence per class, chosen on the TRAIN folds only
  zeroshot     Qwen3-VL sees global view + crop + overlay, writes one root-cause sentence
  rag_visual   same + the K most visually similar TRAIN root causes (CLIP crop embeddings) as examples
  rag_random   same + K random same-class TRAIN root causes (control: style/wording only, no similarity)

Score = BERTScore-F1 (lang=zh -> bert-base-chinese, unrescaled) vs the instance's GT reason: a PROXY, the official
model/normalisation is unknown. Val fold is closer to train than the real test set is, so retrieval gains look optimistic.

    HF_HOME=/tmp2/richard/hf_cache python scripts/text/vlm_text_eval.py --val-fold 1
Outputs are cached per method in data/cache/vlm_text_eval/*.jsonl, so an interrupted run resumes.
"""
import argparse
import json
import random
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from bert_score import BERTScorer

from pvdefect.datasets.labelme import DEFECT_OF, load_train
from pvdefect.models.vlm.client import VlmClient
from pvdefect.models.vlm.rootcause import NAME, ClipEmbedder, ask, distinct
from pvdefect.preprocessing.build_rois import build_roi

def collect(train_root, fold_of, val_fold):
    out = []
    for mod, label in DEFECT_OF.items():
        for s in load_train(train_root, mod):
            for k, sh in enumerate(s.shapes):
                if sh.label == label and sh.reason:
                    out.append(dict(id=f"{s.sample_id}_{mod}_{k}", mod=mod, label=label, path=str(s.image_path), pts=sh.points,
                                    reason=sh.reason, split="val" if fold_of[s.sample_id] == val_fold else "train"))
    return out


def ask_inst(client, inst, roi, examples):
    return ask(client, inst["label"], inst["mod"], roi, examples)


def run_method(name, items, client, cache_dir, workers):
    """items: list of (inst, roi, examples). Resumable; returns {id: text}."""
    path = Path(cache_dir) / f"{name}.jsonl"
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); done[r["id"]] = r["text"]
    todo = [it for it in items if it[0]["id"] not in done]
    print(f"[{name}] {len(done)} cached, {len(todo)} to run", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex, open(path, "a", encoding="utf-8") as f:
        for n, (it, text) in enumerate(zip(todo, ex.map(lambda it: ask_inst(client, *it), todo)), 1):
            done[it[0]["id"]] = text
            f.write(json.dumps({"id": it[0]["id"], "text": text}, ensure_ascii=False) + "\n"); f.flush()
            if n % 40 == 0:
                print(f"  [{name}] {n}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--val-fold", type=int, default=1)
    ap.add_argument("--base-url", default="http://localhost:8288/v1")
    ap.add_argument("--model", default="qwen3-vl-30b-a3b-instruct-fp8")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--random-n", type=int, default=100, help="size of the rag_random control subset")
    ap.add_argument("--limit", type=int, default=None, help="debug: only the first N val instances")
    ap.add_argument("--cache-dir", default="data/cache/vlm_text_eval")
    ap.add_argument("--out", default="data/processed/vlm_text_eval.json")
    a = ap.parse_args()
    Path(a.cache_dir).mkdir(parents=True, exist_ok=True)

    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    inst = collect(a.train_root, fold_of, a.val_fold)
    train = [i for i in inst if i["split"] == "train"]; val = [i for i in inst if i["split"] == "val"][: a.limit]
    print(f"train anomalies {len(train)} | val anomalies {len(val)} ({Counter(i['label'] for i in val)})", flush=True)

    # ROI images for every instance (crop needed for CLIP; global/crop/overlay needed for val prompts)
    cache_img = {}
    def roi_of(i):
        if i["path"] not in cache_img:
            cache_img.clear(); cache_img[i["path"]] = cv2.cvtColor(cv2.imread(i["path"]), cv2.COLOR_BGR2RGB)
        return build_roi(cache_img[i["path"]], i["pts"], crop_side=384, global_side=512)
    rois = {i["id"]: roi_of(i) for i in sorted(train + val, key=lambda x: x["path"])}

    # CLIP crop embeddings (cosine retrieval, same class only, TRAIN only)
    embedder = ClipEmbedder()
    ids_all = [i["id"] for i in train + val]
    emb = dict(zip(ids_all, embedder([rois[i].crop for i in ids_all])))
    print(f"CLIP embeddings on {embedder.dev}", flush=True)
    del embedder

    rng = random.Random(0)
    by_label = {l: [t for t in train if t["label"] == l] for l in NAME}
    def visual(v):
        pool = by_label[v["label"]]; sims = np.array([emb[t["id"]] @ emb[v["id"]] for t in pool])
        return distinct([pool[j]["reason"] for j in np.argsort(-sims)], a.k)
    def rand(v):
        return distinct(rng.sample([t["reason"] for t in by_label[v["label"]]], 40), a.k)

    client = VlmClient(base_url=a.base_url, model=a.model, timeout=900)
    sub = val[: a.random_n]
    outs = {
        "zeroshot": run_method("zeroshot", [(v, rois[v["id"]], None) for v in val], client, a.cache_dir, a.workers),
        "rag_visual": run_method("rag_visual", [(v, rois[v["id"]], visual(v)) for v in val], client, a.cache_dir, a.workers),
        "rag_random": run_method("rag_random", [(v, rois[v["id"]], rand(v)) for v in sub], client, a.cache_dir, a.workers),
    }

    # ---- scoring ----
    scorer = BERTScorer(lang="zh", rescale_with_baseline=False, device="cpu")
    f1 = lambda c, r: scorer.score(c, r, batch_size=64)[2].numpy()
    fixed = {}
    for l in NAME:  # medoid over TRAIN reasons only
        cnt = Counter(t["reason"] for t in by_label[l]); cs = sorted(cnt); w = np.array([cnt[c] for c in cs], float)
        m = f1([c for c in cs for _ in cs], [r for _ in cs for r in cs]).reshape(len(cs), len(cs))
        fixed[l] = cs[int(np.argmax((m * w).sum(1)))]
    outs["fixed"] = {v["id"]: fixed[v["label"]] for v in val}
    print("fixed sentences (train-only medoid):", fixed)

    ids_sub = {v["id"] for v in sub}
    res, per = {}, {}
    for name, o in outs.items():
        vs = [v for v in val if v["id"] in o]
        sc = f1([o[v["id"]] or "無" for v in vs], [v["reason"] for v in vs])
        per[name] = dict(zip([v["id"] for v in vs], sc.tolist()))
        res[name] = dict(n=len(vs), empty=sum(1 for v in vs if not o[v["id"]]), distinct=len({o[v["id"]] for v in vs}),
                         f1_all=float(sc.mean()), **{f"f1_{l}": float(np.mean([s for v, s in zip(vs, sc) if v["label"] == l])) for l in NAME})

    def paired(name, base="fixed", subset=None):
        ids = [v["id"] for v in val if v["id"] in per[name] and (subset is None or v["id"] in subset)]
        d = np.array([per[name][i] - per[base][i] for i in ids]); bs = [rng.choices(range(len(d)), k=len(d)) for _ in range(2000)]
        means = np.sort([d[b].mean() for b in bs]); return float(d.mean()), float(means[50]), float(means[1949]), float((d > 0).mean())
    print(f"\n{'method':11s} {'n':>4s} {'empty':>5s} {'distinct':>8s} {'F1 all':>8s} {'F1 crack':>9s} {'F1 hotspot':>10s}   vs fixed (same items): mean diff [95% CI], win-rate")
    for name in ("fixed", "zeroshot", "rag_visual", "rag_random"):
        r = res[name]; extra = ""
        if name != "fixed":
            d, lo, hi, w = paired(name); extra = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}] win {w:.0%}"
        print(f"{name:11s} {r['n']:4d} {r['empty']:5d} {r['distinct']:8d} {r['f1_all']:8.4f} {r['f1_crack']:9.4f} {r['f1_hotspot']:10.4f}   {extra}")
    d, lo, hi, w = paired("rag_visual", base="rag_random", subset=ids_sub) if "rag_random" in per else (0, 0, 0, 0)
    print(f"\nrag_visual - rag_random on the {len(sub)}-item subset: {d:+.4f} [{lo:+.4f}, {hi:+.4f}] win {w:.0%}   (visual similarity effect beyond just seeing examples)")
    Path(a.out).write_text(json.dumps(dict(summary=res, fixed=fixed, per_item=per, outputs=outs), ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", a.out)


if __name__ == "__main__":
    main()
