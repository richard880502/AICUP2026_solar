"""Root-cause text by CHOOSING a GT-style category sentence (instead of free writing), two selectors:

  vlm   Qwen3-VL (vLLM, off the shelf) sees global view + crop + overlay and the numbered category sentences, answers with a number.
  knn   CLIP nearest TRAIN crops of the same class vote (mean BERTScore-F1 of each category sentence against the neighbours' real reasons).

Modes
  --eval-val N   offline check on N held-out train boxes per class (strict fold): BERTScore proxy of chosen sentence vs the real reason,
                 next to `fixed` (largest category) and `oracle`. Not the official F1_TEXT.
  --submission   rewrite `reason` of the chosen classes in a detection submission (labels/polygons untouched), then run the official check.

    python scripts/text/make_text_choice.py --eval-val 100 --splits data/processed/splits_strict.json --val-fold 0 --taxonomy <tax.json>
    python scripts/text/make_text_choice.py --submission outputs/predictions/det_IR_A_gray_merged.json --out outputs/predictions/det_text_knn.json \
        --method knn --classes hotspot --image-root data/processed/test_ir_gray
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from bert_score import BERTScorer

from pvdefect.datasets.labelme import DEFECT_OF, load_train, test_keys
from pvdefect.inference.submission import official_check
from pvdefect.models.vlm.client import VlmClient, image_part, text_part
from pvdefect.models.vlm.rootcause import ClipEmbedder
from pvdefect.preprocessing.build_rois import build_roi

NAME = {"crack": "破損／裂痕", "hotspot": "熱斑"}
VIEW = {"EO": "可見光影像", "IR": "熱紅外線影像"}


def choice_prompt(label, mod, options):
    p = (f"你是太陽能板檢測專家。下面是一片已確認有「{NAME[label]}」的太陽能板（{VIEW[mod]}）。"
         "圖1是整張影像（紅框為該板），圖2是該板的裁切圖，圖3是疊上紅色標示的裁切圖。\n以下是候選的根因描述：\n")
    p += "\n".join(f"{i + 1}. {o}" for i, o in enumerate(options))
    return p + f"\n請選出最符合這片板的一項，只回傳 JSON：{{\"choice\": 編號}}（1 到 {len(options)}）。"


def vlm_choose(client, label, mod, roi, options):
    schema = {"type": "object", "properties": {"choice": {"type": "integer", "minimum": 1, "maximum": len(options)}}, "required": ["choice"]}
    parts = [text_part(choice_prompt(label, mod, options)), image_part(roi.global_view), image_part(roi.crop), image_part(roi.overlay)]
    for _ in range(2):
        try:
            return int(client.ask_json(parts, schema, max_tokens=20, temperature=0.0)["choice"]) - 1
        except Exception:
            pass
    return None


def train_items(root, splits, hold_fold, label, mod, crop_side=224):
    """[(is_heldout, RoiImages, reason)] for every labelled box of the class; hold_fold=None -> nothing held out."""
    fold_of = dict(zip(*[json.loads(Path(splits).read_text())[k] for k in ("ids", "fold")])) if hold_fold is not None else {}
    out = []
    for s in load_train(root, mod):
        img = None
        for sh in s.shapes:
            if sh.label == label and sh.reason:
                if img is None: img = cv2.cvtColor(cv2.imread(str(s.image_path)), cv2.COLOR_BGR2RGB)
                out.append((hold_fold is not None and fold_of[s.sample_id] == hold_fold, build_roi(img, sh.points, crop_side=crop_side, global_side=512 if mod == "IR" else 512), sh.reason))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--taxonomy", default="data/processed/root_cause_taxonomy.json")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--method", choices=["vlm", "knn"], default="knn")
    ap.add_argument("--classes", nargs="+", default=["hotspot"], choices=["hotspot", "crack"])
    ap.add_argument("--knn", type=int, default=5)
    ap.add_argument("--eval-val", type=int, default=0)
    ap.add_argument("--splits", default="data/processed/splits_strict.json")
    ap.add_argument("--val-fold", type=int, default=0)
    ap.add_argument("--submission"), ap.add_argument("--out")
    ap.add_argument("--image-root", default="data/raw/9_30_test_set")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--make-submission", default="data/raw/9_16_train_set/make_submission.py")
    ap.add_argument("--base-url", default="http://localhost:8288/v1")
    ap.add_argument("--model", default="qwen3-vl-30b-a3b-instruct-fp8")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    tax = json.loads(Path(a.taxonomy).read_text(encoding="utf-8")); client = VlmClient(base_url=a.base_url, model=a.model, timeout=600)
    scorer = BERTScorer(lang="zh", rescale_with_baseline=False, device="cpu"); f1 = lambda c, r: scorer.score(c, r, batch_size=64)[2].numpy()
    clip = ClipEmbedder() if a.method == "knn" else None

    def choose_all(label, mod, queries, train):
        """queries: list of RoiImages -> list of category index; train: [(heldout, roi, reason)] already restricted to the usable pool."""
        cats = tax[label][str(a.k)]; options = [c["medoid"] for c in cats]
        if a.method == "vlm":
            with ThreadPoolExecutor(a.workers) as ex:
                got = list(ex.map(lambda r: vlm_choose(client, label, mod, r, options), queries))
            big = int(np.argmax([c["n_train"] for c in cats])); return [big if g is None else g for g in got], options
        reasons = [r for _, _, r in train]; ur = sorted(set(reasons)); col = {r: i for i, r in enumerate(ur)}
        M = f1([o for o in options for _ in ur], [r for _ in options for r in ur]).reshape(len(options), len(ur)); tcol = np.array([col[r] for r in reasons])
        te = clip([r.crop for _, r, _ in train]); qe = clip([q.crop for q in queries]); nb = np.argsort(-(qe @ te.T), axis=1)[:, : a.knn]
        return [int(np.argmax(M[:, tcol[n]].mean(1))) for n in nb], options

    if a.eval_val:
        for label in a.classes:
            mod = [m for m, l in DEFECT_OF.items() if l == label][0]; items = train_items(a.train_root, a.splits, a.val_fold, label, mod)
            tr = [t for t in items if not t[0]]; va = [t for t in items if t[0]]
            va = [va[i] for i in np.random.default_rng(0).permutation(len(va))[: a.eval_val]]
            pick, options = choose_all(label, mod, [r for _, r, _ in va], tr)
            real = [r for _, _, r in va]; M = np.array([f1([o] * len(real), real) for o in options])  # option x box
            big = int(np.argmax([c["n_train"] for c in tax[label][str(a.k)]])); print("  always-this-option F1:", np.round(M.mean(1), 4).tolist())
            print(f"[{label}/{a.method}] {len(va)} held-out boxes: chosen {M[pick, np.arange(len(va))].mean():.4f} | fixed(largest) {M[big].mean():.4f} | oracle {M.max(0).mean():.4f} | picks {np.bincount(pick, minlength=len(options)).tolist()}")
        return

    sub = json.loads(Path(a.submission).read_text(encoding="utf-8")); changed = 0
    for label in a.classes:
        mod = [m for m, l in DEFECT_OF.items() if l == label][0]
        targets = [(k, j) for k, objs in sub.items() if f"/{mod}/" in k for j, o in enumerate(objs) if o["label"] == label]
        rois = []
        for k, j in targets:
            im = cv2.cvtColor(cv2.imread(str(Path(a.image_root) / k)), cv2.COLOR_BGR2RGB); rois.append(build_roi(im, np.array(sub[k][j]["points"], np.float32), crop_side=224 if a.method == "knn" else 384, global_side=512))
        train = train_items(a.train_root, a.splits, None, label, mod) if a.method == "knn" else None
        pick, options = choose_all(label, mod, rois, train)
        for (k, j), p in zip(targets, pick): sub[k][j]["reason"] = options[p]; changed += 1
        print(f"[{label}] {len(targets)} boxes -> category counts {np.bincount(pick, minlength=len(options)).tolist()}", flush=True)
    Path(a.out).write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
    errs = official_check(a.out, a.make_submission, test_keys("data/raw/9_30_test_set")); print(f"rewrote {changed} reasons | official check:", "OK" if not errs else errs[:5])


if __name__ == "__main__":
    main()
