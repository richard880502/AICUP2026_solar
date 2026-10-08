"""Far-view composite scenes: many shrunk IR images tiled on one 640x512 canvas (test-like: 35-110 panels, ~1 hotspot among many).

Why: test IR images are far, multi-array views (35-110 panels per image) but training hotspot images are close-ups (median 9 panels), and
the plain held-out validation has almost no false positives (A model: 118 candidates, 4 wrong) so it cannot reveal the test failure.
A composite validation has many normal panels per image, so false positives can show up, and the same builder can create training scenes.

  eval   build composites from the held-out fold, run a YOLO weights file, print hotspot precision / recall / F1 per confidence
  train  write a YOLO-seg dataset = the normal train images + N composites of train images (--dataset-name)

    python scripts/pipeline/make_composites.py eval --weights outputs/checkpoints/IR_f1_640_scale065/weights/best.pt --n 150
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from pvdefect.datasets.labelme import load_train
from pvdefect.evaluation.proxy_metric import score
from pvdefect.inference.polygon import simplify
from pvdefect.inference.postprocess import polygon_nms

W, H = 640, 512


def composite(items, rng, smin=0.22, smax=0.40, tries=40):
    """One canvas; returns (canvas BGR, list of {label, points} in canvas coordinates)."""
    canvas = np.zeros((H, W, 3), np.uint8); boxes, shapes = [], []
    for _ in range(tries):
        s = items[int(rng.integers(len(items)))]; k = rng.uniform(smin, smax); w, h = int(s.width * k), int(s.height * k)
        if w < 40 or h < 30: continue
        x, y = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
        if any(x < bx + bw and bx < x + w and y < by + bh and by < y + h for bx, by, bw, bh in boxes): continue
        img = cv2.imread(str(s.image_path)); canvas[y:y + h, x:x + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA); boxes.append((x, y, w, h))
        shapes += [{"label": sh.label, "points": (sh.points * k + [x, y]).tolist()} for sh in s.shapes]
    return canvas, shapes


def build(items, n, seed, outdir, prefix="comp"):
    rng = np.random.default_rng(seed); outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True); gts = {}
    for i in range(n):
        canvas, shapes = composite(items, rng); name = f"{prefix}_{i:04d}"; cv2.imwrite(str(outdir / f"{name}.png"), canvas); gts[name] = shapes
    return gts


def evaluate(a):
    from ultralytics import YOLO
    from pvdefect.inference.yolo_predict import predict_chunked
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    val = [s for s in load_train(a.train_root, "IR") if fold_of[s.sample_id] == a.fold]
    out = Path("data/cache/composites") / f"val_f{a.fold}_n{a.n}"; gts = build(val, a.n, a.seed, out); names = sorted(gts)
    n_pan = np.mean([sum(sh["label"] == "solar_panel" for sh in gts[k]) for k in names]); n_hot = np.mean([sum(sh["label"] == "hotspot" for sh in gts[k]) for k in names])
    print(f"{len(names)} composite scenes | panels/scene {n_pan:.0f} | hotspot/scene {n_hot:.2f} | hotspot per 100 panels {100 * n_hot / n_pan:.2f}")
    gt = {k: [s for s in gts[k]] for k in names}; model = YOLO(a.weights); mnames = model.names; allp = {}
    for k, r in zip(names, predict_chunked(model, [str(out / f"{k}.png") for k in names], conf=min(a.conf), imgsz=640, device=a.device, retina_masks=True, batch=4)):
        cand = {}
        if r.masks is not None:
            for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if len(xy) >= 3: cand.setdefault(mnames[int(c)], ([], []))[0].append(np.asarray(xy, np.float32)); cand[mnames[int(c)]][1].append(float(cf))
        objs = []
        for label, (polys, scores) in cand.items():
            for i in polygon_nms(polys, scores, 0.5, 0.8): objs.append({"label": label, "points": simplify(polys[i], 0.02).tolist(), "conf": scores[i]})
        allp[k] = objs
    res = {}
    for c in sorted(a.conf, reverse=True):
        pred = {k: [o for o in v if o["conf"] >= c or o["label"] == "solar_panel"] for k, v in allp.items()}
        r = score(pred, gt, iou_thr=0.5, classes=("hotspot", "solar_panel"))["per_class"]; h = r["hotspot"]; res[str(c)] = {"hotspot": h, "panel_f1": r["solar_panel"]["f1"]}
        print(f"conf {c:.2f}: hotspot pred {h['n_pred']:4d} TP {h['tp']:3d}/{h['n_gt']} | P {h['precision']:.2f} R {h['recall']:.2f} F1 {h['f1']:.2f} | panel F1 {r['solar_panel']['f1']:.2f}", flush=True)
    if a.out_json: Path(a.out_json).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["eval"])
    ap.add_argument("--weights", required=True), ap.add_argument("--n", type=int, default=150), ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=1), ap.add_argument("--splits", default="data/processed/splits.json"), ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--conf", type=float, nargs="+", default=[0.5, 0.25, 0.1, 0.05]), ap.add_argument("--device", default="0"), ap.add_argument("--out-json", default=None)
    a = ap.parse_args(); evaluate(a)


if __name__ == "__main__":
    main()
