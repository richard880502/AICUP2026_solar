"""Add Qwen3-VL root-cause text to a detection-only submission.

Detections (labels + polygons) are copied unchanged from --submission; only the text of crack / hotspot objects is
(re)generated from that object's own image: global view + crop + overlay (+ optional retrieved training examples).
Falls back to the fixed medoid sentence if the VLM returns nothing. Only `reason` is written (the organiser's sample / make_submission.py format).

    python scripts/text/make_text_submission.py --submission outputs/submissions/uploaded/full_f1_conf0.5_simp.json \
        --out outputs/submissions/uploaded/full_f1_conf0.5_qwen_rag.json --method rag_visual
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from pvdefect.datasets.labelme import DEFECT_OF, load_train, test_keys
from pvdefect.inference.submission import official_check
from pvdefect.models.vlm.client import VlmClient
from pvdefect.models.vlm.rootcause import ClipEmbedder, ask, distinct
from pvdefect.preprocessing.build_rois import build_roi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["fixed", "zeroshot", "rag_visual"], default="rag_visual")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--test-root", default="data/raw/9_30_test_set")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--fixed-json", default="data/processed/reason_baseline.json")
    ap.add_argument("--make-submission", default="data/raw/9_16_train_set/make_submission.py")
    ap.add_argument("--base-url", default="http://localhost:8288/v1")
    ap.add_argument("--model", default="qwen3-vl-30b-a3b-instruct-fp8")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    sub = json.loads(Path(a.submission).read_text(encoding="utf-8"))
    fixed = json.loads(Path(a.fixed_json).read_text(encoding="utf-8"))
    targets = [(k, j, o) for k, objs in sub.items() for j, o in enumerate(objs) if o["label"] in DEFECT_OF.values()]
    print(f"{len(targets)} anomaly objects to write text for (method={a.method})", flush=True)

    imgs = {}
    def load(path):
        if path not in imgs:
            imgs[path] = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        return imgs[path]

    rois = {}
    for k, j, o in sorted(targets):
        rois[(k, j)] = build_roi(load(str(Path(a.test_root) / k)), np.array(o["points"], np.float32), crop_side=384, global_side=512)
    imgs.clear()

    examples = {key: None for key in rois}
    if a.method == "rag_visual":  # nearest TRAIN crops of the same class (all folds: nothing is held out at submission time)
        train = []
        for mod, label in DEFECT_OF.items():
            for s in load_train(a.train_root, mod):
                for sh in s.shapes:
                    if sh.label == label and sh.reason:
                        train.append((label, str(s.image_path), sh.points, sh.reason))
        tcrops = []
        for label, path, pts, _ in sorted(train, key=lambda t: t[1]):
            tcrops.append((label, build_roi(load(path), pts, crop_side=384, global_side=64).crop, _))
        emb = ClipEmbedder()
        te = emb([c for _, c, _ in tcrops]); qe = emb([rois[key].crop for key in rois])
        print(f"CLIP embeddings on {emb.dev}: {len(tcrops)} train crops, {len(qe)} test crops", flush=True)
        for n, key in enumerate(rois):
            label = sub[key[0]][key[1]]["label"]
            idx = [i for i, (l, _, _) in enumerate(tcrops) if l == label]
            order = np.argsort(-(te[idx] @ qe[n]))
            examples[key] = distinct([tcrops[idx[i]][2] for i in order], a.k)

    texts = {}
    if a.method == "fixed":
        texts = {key: fixed[sub[key[0]][key[1]]["label"]] for key in rois}
    else:
        client = VlmClient(base_url=a.base_url, model=a.model, timeout=900)
        keys = list(rois)
        def job(key):
            o = sub[key[0]][key[1]]
            return ask(client, o["label"], "EO" if "/EO/" in key[0] else "IR", rois[key], examples[key])
        with ThreadPoolExecutor(a.workers) as ex:
            for n, (key, t) in enumerate(zip(keys, ex.map(job, keys)), 1):
                texts[key] = t
                if n % 20 == 0:
                    print(f"  {n}/{len(keys)}", flush=True)

    empty = 0
    for (k, j), t in texts.items():
        o = sub[k][j]
        if not t:
            t = fixed[o["label"]]; empty += 1
        o["reason"] = t  # official format: `reason` only (scripts/pipeline/finalize_submission.py enforces the exact layout)
    Path(a.out).write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")

    final = [sub[k][j]["reason"] for (k, j) in texts]
    print(f"\nwrote {a.out} | VLM empty -> fixed fallback: {empty} | distinct sentences: {len(set(final))}/{len(final)} | mean length {np.mean([len(t) for t in final]):.1f} chars")
    trace = {f"{k}#{j}": {"label": sub[k][j]["label"], "text": texts[(k, j)], "examples": examples[(k, j)]} for (k, j) in texts}
    Path(a.out).with_suffix(".trace.json").write_text(json.dumps(trace, ensure_ascii=False, indent=1), encoding="utf-8")
    errs = official_check(a.out, a.make_submission, test_keys(a.test_root))
    print("official format check:", "OK" if not errs else errs[:5])


if __name__ == "__main__":
    main()
