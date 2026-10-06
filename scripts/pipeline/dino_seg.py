"""Frozen DINOv3 encoder + light head: does a stronger pretrained encoder help SMALL IR hotspots?

Semantic segmentation of the IR image into {background, solar_panel, hotspot}; the encoder is frozen (only the head trains), hotspot
polygons are the connected components of the predicted hotspot mask. Evaluated exactly like eval_scaled.py (validation images shrunk
by 1.0 / 0.7 / 0.5 / 0.35 onto a black canvas, same random placement) with the same proxy F1 at IoU 0.5, so the numbers sit next to the
YOLO rows in outputs/experiments. Training uses random down-scaling (0.35-1.0) + flips so the head sees test-like object sizes.
This is a first feasibility probe, not a tuned model: panels merge when touching, so only the hotspot class is scored.

    python scripts/pipeline/dino_seg.py --model dinov3-vitb16-pretrain-lvd1689m --device 0
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from pvdefect.datasets.labelme import load_train
from pvdefect.evaluation.proxy_metric import score

MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_items(root, split_json, fold, train):
    sp = json.loads(Path(split_json).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    return [s for s in load_train(root, "IR") if (fold_of[s.sample_id] != fold) == train]


def render(sample, scale, rng):
    """Image (H,W,3 uint8) shrunk by `scale` onto a black canvas + class mask (0 bg, 1 panel, 2 hotspot) + scaled GT polygons."""
    img = cv2.cvtColor(cv2.imread(str(sample.image_path)), cv2.COLOR_BGR2RGB); H, W = img.shape[:2]
    h, w = max(int(H * scale), 8), max(int(W * scale), 8); ox, oy = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
    canvas = np.zeros_like(img); canvas[oy:oy + h, ox:ox + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    mask = np.zeros((H, W), np.uint8); gt = []
    for lab, val in (("solar_panel", 1), ("hotspot", 2)):
        for sh in sample.shapes:
            if sh.label == lab:
                p = sh.points * scale + [ox, oy]; cv2.fillPoly(mask, [np.round(p).astype(np.int32)], val)
                gt.append({"label": lab, "points": p.tolist()})
    return canvas, mask, gt


class Head(nn.Module):
    def __init__(self, dim, n_cls=3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(dim, 256, 3, padding=1), nn.GroupNorm(16, 256), nn.GELU(), nn.Conv2d(256, 128, 3, padding=1), nn.GroupNorm(16, 128), nn.GELU(), nn.Conv2d(128, n_cls, 1))
    def forward(self, f): return self.net(f)


class Dino(nn.Module):
    """Frozen DINOv3 ViT: returns the patch-token grid (B, C, h, w)."""
    def __init__(self, path, dev, dtype=torch.float16):
        super().__init__(); self.dt = dtype; self.m = AutoModel.from_pretrained(path, dtype=dtype).to(dev).eval(); self.p = self.m.config.patch_size
        self.n_extra = 1 + getattr(self.m.config, "num_register_tokens", 0); self.dim = self.m.config.hidden_size
        for q in self.m.parameters(): q.requires_grad_(False)
    @torch.no_grad()
    def forward(self, x):
        B, _, H, W = x.shape; o = self.m(pixel_values=x.to(self.dt)).last_hidden_state[:, self.n_extra:]
        return o.transpose(1, 2).reshape(B, self.dim, H // self.p, W // self.p).float()


def to_input(imgs, up, dev):
    x = torch.from_numpy(((np.stack(imgs).astype(np.float32) / 255 - MEAN) / STD)).permute(0, 3, 1, 2).to(dev)
    return F.interpolate(x, scale_factor=up, mode="bilinear", align_corners=False)


def predict(enc, head, imgs, up, dev):
    f = enc(to_input(imgs, up, dev)); lg = head(f); H, W = imgs[0].shape[:2]
    return F.interpolate(lg, size=(H, W), mode="bilinear", align_corners=False).softmax(1)


def class_polys(prob, cls, thr=0.5, min_area=12, name="hotspot"):
    """Connected components of {cls prob >= thr} as simplified polygons (touching panels merge into one component)."""
    m = (prob[cls] >= thr).astype(np.uint8); out = []
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        if cv2.contourArea(c) >= min_area:
            a = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True).reshape(-1, 2)
            if len(a) >= 3: out.append({"label": name, "points": a.astype(float).tolist()})
    return out


def hotspot_polys(prob, thr=0.5, min_area=12):
    return class_polys(prob, 2, thr, min_area, "hotspot")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--models-dir", default="/tmp2/richard/models/dinov3")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--up", type=float, default=2.0, help="input upsampling before the ViT (more tokens per object)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="0")
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.7, 0.5, 0.35])
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--eval-only", action="store_true", help="load outputs/checkpoints/dino_head_<tag>.pt instead of training")
    ap.add_argument("--thr", type=float, nargs="+", default=[0.5], help="hotspot probability thresholds to score (the first one is used for test output)")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"], help="encoder precision (ViT-L overflows to NaN in fp16)")
    ap.add_argument("--panel", action="store_true", help="also score solar_panel (components of the panel mask)")
    ap.add_argument("--tag", default="run", help="name used for the saved head and test predictions")
    ap.add_argument("--train-all", action="store_true", help="train on ALL images (fold images then only monitor, leaky)")
    ap.add_argument("--predict-test", default=None, help="test root (e.g. data/raw/9_30_test_set): write hotspot polygons for every test IR image")
    a = ap.parse_args(); dev = f"cuda:{a.device}" if a.device.isdigit() else a.device
    rng = np.random.default_rng(0); torch.manual_seed(0)
    enc = Dino(f"{a.models_dir}/{a.model}", dev, torch.bfloat16 if a.dtype == "bf16" else torch.float16); head = Head(enc.dim).to(dev)
    tr, va = load_items(a.train_root, a.splits, a.fold, True), load_items(a.train_root, a.splits, a.fold, False)
    if a.train_all: tr = tr + va
    print(f"{a.model}: patch {enc.p}, dim {enc.dim} | train {len(tr)} val {len(va)} images | input x{a.up}", flush=True)
    opt = torch.optim.AdamW(head.parameters(), a.lr, weight_decay=1e-4); steps = max(1, a.epochs * (len(tr) // a.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps); w = torch.tensor([0.3, 1.0, 6.0], device=dev)
    t0 = time.time(); head.train()
    if a.eval_only:
        ck = torch.load(f"outputs/checkpoints/dino_head_{a.tag}.pt", map_location=dev); head.load_state_dict(ck["head"]); a.up = ck["up"]; a.epochs = 0
    for ep in range(a.epochs):
        order = rng.permutation(len(tr)); tot = 0.0
        for b in range(0, len(order) - a.batch + 1, a.batch):
            imgs, masks = [], []
            for i in order[b:b + a.batch]:
                sc = float(rng.uniform(0.35, 1.0)) if rng.random() < 0.8 else 1.0
                im, mk, _ = render(tr[i], sc, rng)
                if rng.random() < 0.5: im, mk = im[:, ::-1].copy(), mk[:, ::-1].copy()
                imgs.append(im); masks.append(mk)
            f = enc(to_input(imgs, a.up, dev)); lg = F.interpolate(head(f), size=imgs[0].shape[:2], mode="bilinear", align_corners=False)
            loss = F.cross_entropy(lg, torch.from_numpy(np.stack(masks)).long().to(dev), weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss.detach())
        print(f"  epoch {ep+1}/{a.epochs} loss {tot/(len(order)//a.batch):.4f} ({time.time()-t0:.0f}s)", flush=True)
    head.eval(); results = {}
    Path("outputs/checkpoints").mkdir(parents=True, exist_ok=True)
    if not a.eval_only: torch.save({"head": head.state_dict(), "model": a.model, "up": a.up, "dim": enc.dim}, f"outputs/checkpoints/dino_head_{a.tag}.pt")
    if a.predict_test:
        out = {}
        for pth in sorted(Path(a.predict_test, "test/IR/image").glob("*.jpg")):
            im = cv2.cvtColor(cv2.imread(str(pth)), cv2.COLOR_BGR2RGB)
            with torch.no_grad(): pr = predict(enc, head, [im], a.up, dev)[0].cpu().numpy()
            out[f"test/IR/image/{pth.name}"] = hotspot_polys(pr, a.thr[0])
        Path(f"outputs/experiments/dino_test_hotspots_{a.tag}.json").write_text(json.dumps(out))
        print(f"test: {sum(len(v) for v in out.values())} hotspot polygons in {sum(1 for v in out.values() if v)}/{len(out)} IR images", flush=True)
    classes = ("hotspot", "solar_panel") if a.panel else ("hotspot",)
    print("\nproxy P/R/F1 at IoU 0.5 (same shrink protocol as eval_scaled.py); hotspot thresholds", a.thr)
    for scale in a.scales:
        rng_e = np.random.default_rng(0); probs, gt = {}, {}
        for s_ in va:
            im, _, g = render(s_, scale, rng_e); gt[s_.sample_id] = g
            with torch.no_grad(): probs[s_.sample_id] = predict(enc, head, [im], a.up, dev)[0].cpu().numpy()
        for thr in a.thr:
            pred = {k: hotspot_polys(p_, thr) + (class_polys(p_, 1, 0.5, 50, "solar_panel") if a.panel else []) for k, p_ in probs.items()}
            res = score(pred, gt, iou_thr=0.5, classes=classes)["per_class"]
            key = str(scale) if len(a.thr) == 1 else f"{scale}@thr{thr}"; results[key] = {"0.5": {c: res[c] for c in classes}}
            print(f"  scale {scale:4.2f} thr {thr:.2f}: " + " | ".join(f"{c[:5]} pred {res[c]['n_pred']:4d} TP {res[c]['tp']:4d}/{res[c]['n_gt']} P {res[c]['precision']:.2f} R {res[c]['recall']:.2f} F1 {res[c]['f1']:.2f}" for c in classes), flush=True)
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True); Path(a.out_json).write_text(json.dumps({"model": a.model, "up": a.up, "epochs": a.epochs, "results": results}, indent=1))


if __name__ == "__main__":
    main()
