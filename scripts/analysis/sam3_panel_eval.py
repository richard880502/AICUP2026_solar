"""Panel segmentation: SAM 3 (zero-shot text prompt) vs the YOLO IR model on held-out labelled images.

Panels are well defined and the labels are reliable, so this is one of the few comparisons where local numbers are informative.
GT panels = solar_panel + hotspot polygons (SAM cannot tell them apart; hotspot = a panel too).  Images: fold 1 of splits.json (never seen by
the A model), a fixed random subset.  Polygons are compared by IoU, greedy one-to-one matching; for SAM both the raw mask contour and a
min-area-rectangle quad (what a submission would use) are scored.

  python scripts/analysis/sam3_panel_eval.py yolo   # main env: YOLO A predictions   -> outputs/experiments/sam3_panel/yolo.json
  python scripts/analysis/sam3_panel_eval.py sam3   # sam3 env : SAM 3 predictions   -> outputs/experiments/sam3_panel/sam3.json
  python scripts/analysis/sam3_panel_eval.py score  # main env : compare
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

OUT = Path("outputs/experiments/sam3_panel"); OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path("data/raw/9_16_train_set/train"); MOD = "IR"


def image_ids(n, seed):
    sp = json.load(open("data/processed/splits.json")); ids = [i for i, f in zip(sp["ids"], sp["fold"]) if f == 1]; random.Random(seed).shuffle(ids); return sorted(ids[:n])


def poly_from_mask(m, eps=0.01):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs: return None
    c = max(cs, key=cv2.contourArea)
    if cv2.contourArea(c) < 30: return None
    return cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True).reshape(-1, 2).astype(float).tolist(), cv2.boxPoints(cv2.minAreaRect(c)).astype(float).tolist()


def run_yolo(a):
    from ultralytics import YOLO
    sys.path.insert(0, "scripts/pipeline")
    from pvdefect.inference.yolo_predict import predict_chunked
    from pvdefect.inference.polygon import simplify
    ids = image_ids(a.n, a.seed); m = YOLO(a.yolo); res = {}
    for i, r in zip(ids, predict_chunked(m, [str(ROOT / MOD / "image" / f"{i}.jpg") for i in ids], conf=a.conf, imgsz=a.imgsz, device=a.device, retina_masks=True, batch=8)):
        res[i] = [{"poly": simplify(xy, 0.02).tolist(), "score": float(c)} for xy, c in zip(r.masks.xy, r.boxes.conf.cpu().numpy()) if len(xy) >= 3] if r.masks is not None else []
    json.dump({"ids": ids, "pred": res}, open(OUT / f"{MOD}_yolo.json", "w")); print("yolo", sum(len(v) for v in res.values()), "panels on", len(ids), "images")


def run_sam3(a):
    import torch
    from PIL import Image
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    ids = image_ids(a.n, a.seed); ck = a.sam3_ckpt
    model = build_sam3_image_model(checkpoint_path=ck, load_from_HF=False, device="cuda"); proc = Sam3Processor(model, device="cuda", confidence_threshold=a.sam_thr); res = {}  # the builder only moves the model when device == "cuda": pick the GPU with CUDA_VISIBLE_DEVICES
    for n, i in enumerate(ids):
        img = Image.open(ROOT / MOD / "image" / f"{i}.jpg").convert("RGB")
        with torch.autocast("cuda", dtype=torch.bfloat16): st = proc.set_image(img); out = proc.set_text_prompt(state=st, prompt=a.prompt)
        mk = out["masks"].detach().float().cpu().numpy(); masks = mk.squeeze(1) if mk.ndim == 4 else mk; sc = out["scores"].detach().float().cpu().numpy(); items = []
        for m, s in zip(masks, sc):
            p = poly_from_mask(m > 0)
            if p: items.append({"poly": p[0], "quad": p[1], "score": float(s)})
        res[i] = items
        if n % 10 == 0: print(n, i, len(items), flush=True)
    json.dump({"ids": ids, "pred": res, "prompt": a.prompt}, open(OUT / f"{MOD}_sam3{a.tag}.json", "w")); print("sam3", sum(len(v) for v in res.values()), "panels on", len(ids), "images")


def gt_panels(i):
    sys.path.insert(0, ".")
    from pvdefect.datasets.labelme import load_train
    global _GT
    if "_GT" not in globals(): _GT = {s.sample_id: [np.asarray(sh.points) for sh in s.shapes if sh.label in ("solar_panel", "hotspot", "crack") and cv2.contourArea(np.asarray(sh.points, np.float32)) >= 50] for s in load_train(str(ROOT), MOD)}
    return _GT[i]


def match(preds, gts, thr):
    from shapely.geometry import Polygon
    P = [Polygon(p).buffer(0) for p in preds if len(p) >= 3]; G = [Polygon(g).buffer(0) for g in gts]
    pairs = sorted(((p.intersection(g).area / max(p.union(g).area, 1e-9), i, j) for i, p in enumerate(P) for j, g in enumerate(G) if p.intersects(g)), reverse=True); up, ug, ious = set(), set(), []
    for v, i, j in pairs:
        if v < thr: break
        if i in up or j in ug: continue
        up.add(i); ug.add(j); ious.append(v)
    return len(ious), len(P), len(G), ious


def score(a):
    y = json.load(open(OUT / f"{MOD}_yolo.json")); s = json.load(open(OUT / f"{MOD}_sam3{a.tag}.json")); ids = y["ids"]; rows = []
    variants = [("YOLO A（conf %.2f）" % a.conf, lambda i: [d["poly"] for d in y["pred"][i]])]
    for t in (0.05, 0.1, 0.3):
        variants.append((f"SAM3 輪廓 score>={t}", lambda i, t=t: [d["poly"] for d in s["pred"][i] if d["score"] >= t])); variants.append((f"SAM3 矩形 score>={t}", lambda i, t=t: [d["quad"] for d in s["pred"][i] if d["score"] >= t]))
    print(f"{len(ids)} 張留出 IR 圖；GT 面板 {sum(len(gt_panels(i)) for i in ids)} 片；提示詞：{s.get('prompt')}\n")
    print(f"{'方法':26s} {'預測':>5s} | " + " | ".join(f"IoU>={t}: P / R / F1" for t in (0.5, 0.75, 0.9)) + " | 命中的平均 IoU")
    for name, fn in variants:
        cells = []; allious = []
        for thr in (0.5, 0.75, 0.9):
            tp = npred = ngt = 0
            for i in ids:
                m, np_, ng, ious = match(fn(i), gt_panels(i), thr); tp += m; npred += np_; ngt += ng
                if thr == 0.5: allious += ious
            p = tp / max(npred, 1); r = tp / max(ngt, 1); cells.append(f"{p:.2f} / {r:.2f} / {2 * p * r / max(p + r, 1e-9):.2f}")
        print(f"{name:26s} {npred:5d} | " + " | ".join(f"{c:>20s}" for c in cells) + f" | {np.mean(allious):.3f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["yolo", "sam3", "score"]); ap.add_argument("--n", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="1"); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--yolo", default="outputs/checkpoints/IR_f1_640_scale065/weights/best.pt")
    ap.add_argument("--sam3-ckpt", default="/tmp2/richard/sam3_work/weights/sam3.pt"); ap.add_argument("--prompt", default="solar panel"); ap.add_argument("--modality", default="IR", choices=["IR", "EO"]); ap.add_argument("--imgsz", type=int, default=640); ap.add_argument("--sam-thr", type=float, default=0.5); ap.add_argument("--tag", default=""); a = ap.parse_args(); global MOD; MOD = a.modality
    {"yolo": run_yolo, "sam3": run_sam3, "score": score}[a.mode](a)


if __name__ == "__main__":
    main()
