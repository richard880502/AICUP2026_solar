"""Panel-centric hotspot stage: rectified panel ROIs -> frozen DINOv3 features (hotspot-vs-normal panel classifier input).

Hotspot labels are whole-panel polygons (area ~0.98x the panel's in the same image), so stage 2 is a per-panel classification on a
perspective-rectified, fixed-size crop; the emitted hotspot polygon is the panel polygon itself.
  rectify   quad of the polygon (convex hull -> 4 vertices), +MARGIN context, perspective-warped so the longer side is SIDE px,
            aspect ratio kept, padded to SIDE x SIDE (no stretching)
  mode raw  grey replicated to 3 channels, panel-percentile normalised (P2..P98)            [experiment A]
  mode rel  [raw, robust Z (median/MAD, clip +-4), local contrast (grey - gaussian s=3)]   [experiment B]
  jitter    corner shift (3% of side), scale +-7%, small rotation: simulates imperfect predicted panels (train on clean + jittered)
Features = mean and max over DINOv3-B patch tokens (1536-d). Output npz is read by scripts/analysis/roi_hotspot_eval.py.

    python scripts/pipeline/panel_roi.py --mode raw --device 0
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dino_seg import Dino
from pvdefect.datasets.labelme import load_train

SIDE, MARGIN = 224, 0.10
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


def quad_of(poly):
    hull = cv2.convexHull(np.asarray(poly, np.float32)); peri = cv2.arcLength(hull, True)
    q = None
    for eps in np.linspace(0.005, 0.25, 60) * peri:
        a = cv2.approxPolyDP(hull, eps, True).reshape(-1, 2)
        if len(a) == 4: q = a.astype(np.float32); break
    if q is None: q = cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)
    s = q.sum(1); d = np.diff(q, axis=1)[:, 0]  # order: top-left, top-right, bottom-right, bottom-left
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], np.float32)


def jitter_quad(q, rng, shift=0.03, scale=0.07, rot=4.0):
    c = q.mean(0); side = np.sqrt(abs(cv2.contourArea(q))) + 1e-6
    ang = np.deg2rad(rng.uniform(-rot, rot)); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    return ((q - c) @ R.T * rng.uniform(1 - scale, 1 + scale) + c + rng.normal(0, shift * side, q.shape)).astype(np.float32)


def rectify(gray, q):
    """Warp quad (+margin) to a SIDE x SIDE canvas, long side = SIDE, aspect kept; returns (crop float32 0-1, valid mask)."""
    c = q.mean(0); q = c + (q - c) * (1 + 2 * MARGIN)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2; h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    k = SIDE / max(w, h, 1e-3); tw, th = max(int(round(w * k)), 4), max(int(round(h * k)), 4); ox, oy = (SIDE - tw) // 2, (SIDE - th) // 2
    dst = np.array([[ox, oy], [ox + tw, oy], [ox + tw, oy + th], [ox, oy + th]], np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    crop = cv2.warpPerspective(gray, M, (SIDE, SIDE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpPerspective(np.ones_like(gray), M, (SIDE, SIDE), flags=cv2.INTER_NEAREST) > 0
    return crop, valid


def to_channels(crop, valid, mode):
    v = crop[valid] if valid.sum() > 20 else crop.ravel()
    p2, p98 = np.percentile(v, 2), np.percentile(v, 98); raw = np.clip((crop - p2) / max(p98 - p2, 1e-3), 0, 1) * valid
    if mode == "raw": return np.stack([raw] * 3, -1)
    med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826 + 1e-3
    z = (np.clip((crop - med) / mad, -4, 4) + 4) / 8 * valid
    con = np.clip((crop - cv2.GaussianBlur(crop, (0, 0), 3) + 0.25) / 0.5, 0, 1) * valid
    return np.stack([raw, z, con], -1).astype(np.float32)


@torch.no_grad()
def embed(enc, chans, dev):
    x = torch.from_numpy(((np.stack(chans) - MEAN) / STD).astype(np.float32)).permute(0, 3, 1, 2).to(dev)
    f = enc(x)  # (B, C, h, w)
    return torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1).cpu().numpy().astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="raw", choices=["raw", "rel"])
    ap.add_argument("--model", default="dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--models-dir", default="/tmp2/richard/models/dinov3")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits_strict.json")
    ap.add_argument("--jitter-copies", type=int, default=1)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(); dev = f"cuda:{a.device}"; rng = np.random.default_rng(0)
    enc = Dino(f"{a.models_dir}/{a.model}", dev); sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    F, Y, FOLD, IMG, AREA, JIT, buf, meta = [], [], [], [], [], [], [], []

    def flush():
        if buf: F.append(embed(enc, buf, dev)); buf.clear()
    for n, s in enumerate(load_train(a.train_root, "IR")):
        gray = cv2.imread(str(s.image_path), 0).astype(np.float32) / 255
        for sh in s.shapes:
            if sh.label not in ("solar_panel", "hotspot") or cv2.contourArea(np.asarray(sh.points, np.float32)) < 20: continue
            q = quad_of(sh.points)
            for j in range(1 + a.jitter_copies):
                crop, valid = rectify(gray, q if j == 0 else jitter_quad(q, rng))
                buf.append(to_channels(crop, valid, a.mode)); Y.append(sh.label == "hotspot"); FOLD.append(fold_of[s.sample_id]); IMG.append(s.sample_id); AREA.append(cv2.contourArea(q)); JIT.append(j > 0)
            if len(buf) >= 256: flush()
        if n % 200 == 0: print(f"  {n}/1046 images, {sum(len(f) for f in F) + len(buf)} crops", flush=True)
    flush(); out = a.out or f"outputs/checkpoints/roi_feats_{a.mode}.npz"
    np.savez_compressed(out, feats=np.concatenate(F), y=np.array(Y), fold=np.array(FOLD), img=np.array(IMG), area=np.array(AREA), jitter=np.array(JIT))
    print("saved", out, np.concatenate(F).shape)


if __name__ == "__main__":
    main()
