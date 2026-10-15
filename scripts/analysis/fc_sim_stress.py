"""Labelled stand-in for the false-colour TEST domain: simulate the false-colour pipeline on held-out TRAIN images and measure the damage.

Simulation (per image): per-image percentile stretch of the grey image -> INFERNO -> JPEG (test files: quality ~95 from their quantisation tables)
-> our inverse-LUT conversion back to grey (the same thing done to the 200 false-colour test images).  The stretch percentile is CALIBRATED so that
image-level statistics (median, p5-p95 range of non-black pixels) match the real converted false-colour test images.

Steps
  calib  statistics of train originals / real false-colour test / simulated variants -> pick the variant
  eval   models on held-out fold-1 images, original vs simulated (same GT polygons): hotspot P/R/F1 at IoU 0.5, conf 0.1 and 0.25, per-panel consistency
  dino   DINOv3 embeddings of simulated panels: k-NN domain vote against the panel_feature_space cache (train / test grey / test false-colour)

    python scripts/analysis/fc_sim_stress.py --device 1
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, ".")
from pvdefect.datasets.labelme import load_train  # noqa: E402
from pvdefect.evaluation.proxy_metric import score  # noqa: E402
from pvdefect.inference.polygon import simplify  # noqa: E402
from pvdefect.inference.postprocess import polygon_nms  # noqa: E402
from pvdefect.inference.yolo_predict import predict_chunked  # noqa: E402

LUT = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(256, 1), cv2.COLORMAP_INFERNO).reshape(256, 3).astype(np.float32); TREE = cKDTree(LUT)
OUT = Path("outputs/experiments/fc_sim"); CACHE = Path("data/cache/fc_sim")
MODELS = [("IR_f1_640_scale065", "A (#19 0.219)"), ("IR_f1_640_shuffle_flipud", "shuffle (#20 0.221)"), ("IR_f1_640_transplantv2_flipud", "v2 (#21 0.307)"),
          ("IR_f1_640_transplantv3big_flipud", "v3big (#22 0.325)"), ("IR_f1_640_transplantv23_area_flipud", "A1 (not uploaded)"),
          ("IR_f1_640_transplantv5area_flipud", "v5 ALL-TRAIN leak (#24 0.332)"), ("IR_f1_640_transplantv6a_flipud", "v6a ALL-TRAIN leak (#25 0.349)")]


def simulate(gray, pct, jpeg):
    g = gray.copy(); m = g > 5
    if m.sum() > 50:
        lo, hi = (np.percentile(g[m], pct), np.percentile(g[m], 100 - pct)) if pct > 0 else (g[m].min(), g[m].max())
        g = np.where(m, np.clip((g.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255), 0).astype(np.uint8)
    col = cv2.applyColorMap(g, cv2.COLORMAP_INFERNO); col[~m] = 0
    if jpeg: col = cv2.imdecode(cv2.imencode(".jpg", col, [cv2.IMWRITE_JPEG_QUALITY, jpeg])[1], 1)
    _, idx = TREE.query(col.reshape(-1, 3).astype(np.float32), workers=8); out = idx.reshape(gray.shape).astype(np.uint8); out[col.sum(2) < 30] = 0
    return out


def img_stats(g):
    nz = g[g > 5]; return (float(np.median(nz)), float(np.percentile(nz, 95) - np.percentile(nz, 5))) if nz.size > 50 else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="1"); ap.add_argument("--jpeg", type=int, default=95); ap.add_argument("--pcts", type=float, nargs="+", default=[0, 0.5, 1, 2, 5]); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); rep = []
    sp = json.load(open("data/processed/splits.json")); fo = dict(zip(sp["ids"], sp["fold"])); val = [s for s in load_train("data/raw/9_16_train_set/train", "IR") if fo[s.sample_id] == 1]
    cols = sorted(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    real = np.array([x for x in (img_stats(cv2.imread(f"data/processed/test_ir_gray/{k}", 0)) for k in cols) if x]); orig = np.array([x for x in (img_stats(cv2.imread(str(s.image_path), 0)) for s in val) if x])
    rep.append(f"[calib] median / p5-p95 range of non-black pixels (medians over images): train held-out {np.median(orig[:, 0]):.0f} / {np.median(orig[:, 1]):.0f} | real false-colour test {np.median(real[:, 0]):.0f} / {np.median(real[:, 1]):.0f}")
    from scipy.stats import ks_2samp
    best = None
    for p in a.pcts:
        st = np.array([x for x in (img_stats(simulate(cv2.imread(str(s.image_path), 0), p, a.jpeg)) for s in val[::3]) if x]); d = ks_2samp(st[:, 0], real[:, 0]).statistic + ks_2samp(st[:, 1], real[:, 1]).statistic
        rep.append(f"[calib] stretch pct {p:>4}: sim median {np.median(st[:, 0]):.0f} range {np.median(st[:, 1]):.0f} | KS(median)+KS(range) vs real = {d:.2f}")
        if best is None or d < best[0]: best = (d, p)
    pct = best[1]; rep.append(f"[calib] chosen stretch percentile {pct} with JPEG {a.jpeg}"); print("\n".join(rep), flush=True)
    paths = {"original": [], "simulated": []}
    for tag in paths:
        d = CACHE / tag; d.mkdir(parents=True, exist_ok=True)
        for s in val:
            g = cv2.imread(str(s.image_path), 0); im = g if tag == "original" else simulate(g, pct, a.jpeg); p = d / f"{s.sample_id}.png"; cv2.imwrite(str(p), im); paths[tag].append(str(p))
    gt = {s.sample_id: [{"label": sh.label, "points": sh.points.tolist()} for sh in s.shapes] for s in val}; n_gt = sum(sh.label == "hotspot" for s in val for sh in s.shapes)
    rep.append(f"\n[eval] held-out fold 1: {len(val)} images, {n_gt} GT hotspot panels; hotspot P/R/F1 at IoU 0.5; 'kept' = GT hotspots found on the original that are still found on the simulated image")
    for ck, lab in MODELS:
        model = YOLO(f"outputs/checkpoints/{ck}/weights/best.pt"); names = model.names; res = {}
        for tag in paths:
            allp = {}
            for s, r in zip(val, predict_chunked(model, paths[tag], conf=0.1, imgsz=640, device=a.device, retina_masks=True, batch=8)):
                cand = {}
                if r.masks is not None:
                    for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        if len(xy) >= 3: cand.setdefault(names[int(c)], ([], []))[0].append(np.asarray(xy, np.float32)); cand[names[int(c)]][1].append(float(cf))
                allp[s.sample_id] = [{"label": l, "points": simplify(ps[i], 0.02).tolist(), "conf": sc[i]} for l, (ps, sc) in cand.items() for i in polygon_nms(ps, sc, 0.5, 0.8)]
            res[tag] = allp
        line = f"{lab:32s}"
        for c in (0.1, 0.25):
            for tag in paths:
                pred = {k: [o for o in v if (o["label"] == "solar_panel" and o["conf"] >= 0.5) or (o["label"] == "hotspot" and o["conf"] >= c)] for k, v in res[tag].items()}
                h = score(pred, gt, iou_thr=0.5, classes=("hotspot", "solar_panel"))["per_class"]["hotspot"]; line += f" | c{c} {tag[:4]} n{h['n_pred']:4d} P{h['precision']:.2f} R{h['recall']:.2f} F1 {h['f1']:.2f}"
        from shapely.geometry import Polygon
        def found(allp):
            out = set()
            for s in val:
                P = [Polygon(o["points"]).buffer(0) for o in allp[s.sample_id] if o["label"] == "hotspot" and o["conf"] >= 0.1]
                for j, sh in enumerate(x for x in s.shapes if x.label == "hotspot"):
                    G = Polygon(sh.points).buffer(0)
                    if any(G.intersection(q).area / max(G.union(q).area, 1e-9) >= 0.5 for q in P): out.add((s.sample_id, j))
            return out
        fo_, fs_ = found(res["original"]), found(res["simulated"]); line += f" | kept {len(fo_ & fs_)}/{len(fo_)} new {len(fs_ - fo_)}"; rep.append(line); print(line, flush=True)
    # DINOv3: where do simulated panels land?
    import torch
    from panel_feature_space import canon, dino_embed
    from panel_roi import quad_of
    from sklearn.neighbors import NearestNeighbors
    cache = np.load("outputs/experiments/panel_space/cache.npz", allow_pickle=True); rows = json.loads(str(cache["rows"])); E = cache["dino"]; dom = np.array([r["domain"] for r in rows]); img = np.array([r["img"] for r in rows])
    vid = {s.sample_id for s in val}; keep = ~np.isin(img, list(vid)); nn = NearestNeighbors(n_neighbors=10, metric="cosine").fit(E[keep]); dref = dom[keep]
    for tag in paths:
        crops = []
        for s, p in zip(val, paths[tag]):
            g = cv2.imread(p, 0)
            for sh in s.shapes:
                if sh.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(sh.points, np.float32)) >= 150: crops.append(canon(g, quad_of(sh.points)))
        rng = np.random.default_rng(0); crops = np.stack(crops); crops = crops[rng.choice(len(crops), min(3000, len(crops)), replace=False)]
        e = dino_embed(crops, f"cuda:{a.device}"); _, j = nn.kneighbors(e); v = dref[j]
        rep.append(f"[dino] {tag:9s} held-out panels ({len(crops)}): 10-NN domain vote  train {np.mean(v == 'train'):.0%} | test grey {np.mean(v == 'test grey'):.0%} | test false-colour {np.mean(v == 'test false-colour'):.0%}")
        print(rep[-1], flush=True); torch.cuda.empty_cache()
    (OUT / "report.txt").write_text("\n".join(rep) + "\n")


if __name__ == "__main__":
    main()
