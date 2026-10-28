"""Stress sets S0-S3 built from the held-out fold-1 images (labelled), to see whether any of them ranks models like the leaderboard.

  S0  original images
  S1  photometric only: false-colour round trip (0.5 % stretch, INFERNO, JPEG 95, inverse LUT)
  S2  geometric only: 3x3 mosaics of different held-out images (tiles shrunk to 1/3 -> dense arrays of ~50 px mostly portrait panels, like the
      false-colour test scenes), --passes random mosaics per image
  S3  S2 + S1
Hotspot P/R/F1 at IoU 0.5 (proxy_metric), hotspot conf 0.1 and 0.25.  Only models trained WITHOUT fold 1 can be ranked fairly; all-train models are
listed for reference (they saw these images).

    python scripts/analysis/fc_stress_sets.py --device 1
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, ".")
from fc_sim_stress import simulate  # noqa: E402
from pvdefect.datasets.labelme import load_train  # noqa: E402
from pvdefect.evaluation.proxy_metric import score  # noqa: E402
from pvdefect.inference.polygon import simplify  # noqa: E402
from pvdefect.inference.postprocess import polygon_nms  # noqa: E402
from pvdefect.inference.yolo_predict import predict_chunked  # noqa: E402

CACHE = Path("data/cache/fc_stress"); OUT = Path("outputs/experiments/fc_sim")
MODELS = [("IR_f1_640_scale065", "A          #19 0.219"), ("IR_f1_640_shuffle_flipud", "shuffle    #20 0.221"), ("IR_f1_640_transplantv2_flipud", "v2         #21 0.307"),
          ("IR_f1_640_transplantv3big_flipud", "v3big      #22 0.325"), ("IR_f1_640_transplantv23_area_flipud", "A1         (none)"),
          ("IR_f1_640_transplantv6a_flipud", "v6a LEAK   #25 0.349")]


def mosaics(val, n, passes, rng):
    H, W = 512, 640; h, w = H // n, W // n; out = []
    for _ in range(passes):
        order = rng.permutation(len(val))
        for b in range(0, len(order) - n * n + 1, n * n):
            frame = np.zeros((H, W), np.uint8); shapes = []
            for t, j in enumerate(order[b:b + n * n]):
                s = val[j]; g = cv2.imread(str(s.image_path), 0); sy, sx = h / g.shape[0], w / g.shape[1]; oy, ox = (t // n) * h, (t % n) * w
                frame[oy:oy + h, ox:ox + w] = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
                shapes += [{"label": sh.label, "points": (np.asarray(sh.points) * [sx, sy] + [ox, oy]).tolist()} for sh in s.shapes]
            out.append((frame, shapes))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="1"); ap.add_argument("--passes", type=int, default=4); ap.add_argument("--models", nargs="*", default=None, help="checkpoint=label (default: the built-in list)"); a = ap.parse_args()
    models = [tuple(m.split("=", 1)) for m in a.models] if a.models else MODELS
    sp = json.load(open("data/processed/splits.json")); fo = dict(zip(sp["ids"], sp["fold"])); val = [s for s in load_train("data/raw/9_16_train_set/train", "IR") if fo[s.sample_id] == 1]
    rng = np.random.default_rng(0); base = [(cv2.imread(str(s.image_path), 0), [{"label": sh.label, "points": np.asarray(sh.points).tolist()} for sh in s.shapes]) for s in val]
    geo = mosaics(val, 3, a.passes, rng)
    sets = {"S0 original": base, "S1 photometric": [(simulate(g, 0.5, 95), sh) for g, sh in base], "S2 geometric 3x3": geo, "S3 geometric+photometric": [(simulate(g, 0.5, 95), sh) for g, sh in geo]}
    paths, gts = {}, {}
    for name, frames in sets.items():
        d = CACHE / name.split()[0]; d.mkdir(parents=True, exist_ok=True); paths[name] = []; gts[name] = {}
        for i, (g, sh) in enumerate(frames):
            p = d / f"{i:05d}.png"; cv2.imwrite(str(p), g); paths[name].append(str(p)); gts[name][f"{i:05d}"] = sh
        nh = sum(o["label"] == "hotspot" for v in gts[name].values() for o in v); print(f"{name}: {len(frames)} images, {nh} GT hotspots", flush=True)
    rep = []
    for ck, lab in models:
        m = YOLO(f"outputs/checkpoints/{ck}/weights/best.pt"); names = m.names; line = f"{lab:22s}"
        for name in sets:
            allp = {}
            for i, r in enumerate(predict_chunked(m, paths[name], conf=0.1, imgsz=640, device=a.device, retina_masks=True, batch=8)):
                cand = {}
                if r.masks is not None:
                    for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                        if len(xy) >= 3: cand.setdefault(names[int(c)], ([], []))[0].append(np.asarray(xy, np.float32)); cand[names[int(c)]][1].append(float(cf))
                allp[f"{i:05d}"] = [{"label": l, "points": simplify(ps[j], 0.02).tolist(), "conf": sc[j]} for l, (ps, sc) in cand.items() for j in polygon_nms(ps, sc, 0.5, 0.8)]
            pred = {k: [o for o in v if (o["label"] == "solar_panel" and o["conf"] >= 0.5) or (o["label"] == "hotspot" and o["conf"] >= 0.1)] for k, v in allp.items()}
            r = score(pred, gts[name], iou_thr=0.5, classes=("hotspot", "solar_panel"))["per_class"]; h = r["hotspot"]
            line += f" | {name.split()[0]} n{h['n_pred']:4d} P{h['precision']:.2f} R{h['recall']:.2f} F1 {h['f1']:.2f} pan {r['solar_panel']['f1']:.2f}"
        rep.append(line); print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "stress_sets.txt").write_text("\n".join(rep) + "\n")


if __name__ == "__main__":
    main()
