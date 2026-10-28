"""Per-panel hotspot classifier: fine-tune EfficientNet-B0 on rectified panel crops, trained with / without domain randomisation.

Same split and stress test as the YOLO ranking (strict dense-scene split, fold 1 = held-out group 35):
  train data   all hotspot panels of the train folds (+3 jittered copies) and 10 random normal panels per image, each in the variants
               orig (grey) / rt_rand (grey -> random stretch -> INFERNO -> JPEG -> inverse LUT) / colour_rand (same, kept coloured)
  model        timm efficientnet_b0 (ImageNet), 1 logit, BCE, 25% positives per batch, flips + brightness jitter, AdamW + cosine
  evaluation   ALL panels of the held-out group under orig / rt_stress / colour_stress (p1-p99 stretch + JPEG90): AUC, AP, and per-image top-1
               (the hotspot panel has the highest score among the image's panels)
Trained three ways: grey only | grey + rt_rand + colour_rand | colour only.

    python scripts/pipeline/effnet_hotspot.py --device 0
"""
import argparse
import collections
import json
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, "scripts/pipeline")
from panel_roi import jitter_quad, quad_of  # noqa: E402
from roundtrip_stress import roundtrip  # noqa: E402

from pvdefect.datasets.labelme import load_train  # noqa: E402

SIDE, MARGIN = 192, 0.10


def warp(img, q):
    """Perspective-rectify the quad (+margin) of a HxW or HxWxC image onto a SIDE x SIDE canvas, long side = SIDE, aspect kept."""
    c = q.mean(0); q = c + (q - c) * (1 + 2 * MARGIN)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2; h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    k = SIDE / max(w, h, 1e-3); tw, th = max(int(round(w * k)), 4), max(int(round(h * k)), 4); ox, oy = (SIDE - tw) // 2, (SIDE - th) // 2
    dst = np.array([[ox, oy], [ox + tw, oy], [ox + tw, oy + th], [ox, oy + th]], np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(q, dst), (SIDE, SIDE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def crop_grey(g, q):
    c = warp(g, q).astype(np.float32); valid = warp(np.full(g.shape, 255, np.uint8), q) > 0; v = c[valid] if valid.sum() > 20 else c.ravel()
    p2, p98 = np.percentile(v, 2), np.percentile(v, 98); n = np.clip((c - p2) / max(p98 - p2, 1e-3), 0, 1) * valid
    return (np.repeat(n[..., None], 3, -1) * 255).astype(np.uint8)


def crop_colour(bgr, q): return warp(bgr, q)[:, :, ::-1].copy()


def image_variant(g, variant, rng):
    if variant == "orig": return "grey", g
    if variant == "rt_stress": return "grey", cv2.cvtColor(roundtrip(g, True, 90), cv2.COLOR_BGR2GRAY)
    if variant == "colour_stress": return "colour", roundtrip(g, True, 90, inverse=False)
    stretch, jpeg = bool(rng.random() < 0.5), int(rng.integers(80, 96))
    if variant == "rt_rand": return "grey", cv2.cvtColor(roundtrip(g, stretch, jpeg), cv2.COLOR_BGR2GRAY)
    return "colour", roundtrip(g, stretch, jpeg, inverse=False)  # colour_rand


def build(items, variants, neg_per_image, jitter_copies, rng, held_out):
    """Returns {variant: (crops uint8 N,S,S,3)}, labels, image ids (same order for every variant)."""
    out = {v: [] for v in variants}; Y, IMG = [], []
    for v in variants:
        r2 = np.random.default_rng(0)
        for s in items:
            g = cv2.imread(str(s.image_path), 0); kind, im = image_variant(g, v, r2); shapes = [sh for sh in s.shapes if sh.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(sh.points, np.float32)) >= 20]
            if held_out: pick = shapes
            else:
                neg = [sh for sh in shapes if sh.label == "solar_panel"]; rs = np.random.default_rng(zlib.crc32(s.sample_id.encode())); idx = rs.permutation(len(neg))[:neg_per_image]
                pick = [sh for sh in shapes if sh.label == "hotspot"] + [neg[i] for i in idx]
            for sh in pick:
                q = quad_of(sh.points); qs = [q] + ([jitter_quad(q, r2) for _ in range(jitter_copies)] if (sh.label == "hotspot" and not held_out) else [])
                for qq in qs:
                    out[v].append(crop_grey(im, qq) if kind == "grey" else crop_colour(im, qq))
                    if v == variants[0]: Y.append(sh.label == "hotspot"); IMG.append(s.sample_id)
        out[v] = np.stack(out[v]); print(f"  [{'held-out' if held_out else 'train'}/{v}] {len(out[v])} crops", flush=True)
    return out, np.array(Y), np.array(IMG)


def to_tensor(x, dev):
    t = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
    return (t - torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]) / torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]


def train(name, X, Y, dev, steps, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = timm.create_model("efficientnet_b0", pretrained=True, pretrained_cfg_overlay=dict(file="/tmp2/richard/models/efficientnet_b0/model.safetensors"), num_classes=1).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-2); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    pos, neg = np.nonzero(Y)[0], np.nonzero(~Y)[0]; t0 = time.time(); m.train()
    for it in range(steps):
        idx = np.concatenate([rng.choice(pos, 16), rng.choice(neg, 48)]); xb = to_tensor(X[idx], dev); yb = torch.from_numpy(Y[idx].astype(np.float32)).to(dev)
        if rng.random() < 0.5: xb = xb.flip(3)
        if rng.random() < 0.5: xb = xb.flip(2)
        xb = xb * float(rng.uniform(0.9, 1.1)) + float(rng.uniform(-0.1, 0.1))
        loss = F.binary_cross_entropy_with_logits(m(xb).squeeze(1), yb); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if it % 300 == 0: print(f"  [{name}] step {it}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)", flush=True)
    return m.eval()


@torch.no_grad()
def score(m, X, dev): return np.concatenate([m(to_tensor(X[b:b + 256], dev)).squeeze(1).cpu().numpy() for b in range(0, len(X), 256)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="0"); ap.add_argument("--splits", default="data/processed/splits_dense35.json"); ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--neg-per-image", type=int, default=10); ap.add_argument("--out", default="outputs/experiments/effnet_hotspot.json")
    a = ap.parse_args(); dev = f"cuda:{a.device}"; sp = json.loads(Path(a.splits).read_text()); fo = dict(zip(sp["ids"], sp["fold"])); items = load_train(a.train_root, "IR")
    tr = [s for s in items if fo[s.sample_id] != 1]; te = [s for s in items if fo[s.sample_id] == 1]; rng = np.random.default_rng(0)
    print("building crops"); Xtr, Ytr, _ = build(tr, ["orig", "rt_rand", "colour_rand"], a.neg_per_image, 3, rng, False)
    Xte, Yte, IMGte = build(te, ["orig", "rt_stress", "colour_stress"], 0, 0, rng, True)
    by = collections.defaultdict(list)
    for k, i in enumerate(IMGte): by[i].append(k)
    print(f"\n留出分組 35：{int(Yte.sum())} 個 hotspot / {len(Yte)} 個面板；訓練 {int(Ytr.sum())} 正 / {int((~Ytr).sum())} 負（每個變體）")
    res = {}
    for name, vs in (("灰階 only", ["orig"]), ("灰階 + 往返增強 + 彩色增強", ["orig", "rt_rand", "colour_rand"]), ("彩色 only", ["colour_rand"])):
        X = np.concatenate([Xtr[v] for v in vs]); Y = np.concatenate([Ytr] * len(vs)); m = train(name, X, Y, dev, a.steps); res[name] = {}
        for tv in ("orig", "rt_stress", "colour_stress"):
            s_ = score(m, Xte[tv], dev); n = top1 = 0
            for i, idx in by.items():
                idx = np.array(idx)
                if Yte[idx].sum() != 1: continue
                n += 1; top1 += int((s_[idx] > s_[idx][Yte[idx]][0]).sum()) == 0
            res[name][tv] = {"auc": float(roc_auc_score(Yte, s_)), "ap": float(average_precision_score(Yte, s_)), "top1": f"{top1}/{n}"}
            print(f"RESULT {name:26s} {tv:14s} AUC {res[name][tv]['auc']:.3f} AP {res[name][tv]['ap']:.3f} 每張選對 {top1}/{n} ({100 * top1 / max(n, 1):.0f}%)", flush=True)
        del m; torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
