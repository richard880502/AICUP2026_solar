"""Perturbation-consistency filtering of hotspot detections (inference-time invariance to the per-image auto-stretch).

Idea (literature: palette/brightness-consistency training of Lysyi et al. 2025, DARTH detection-consistency, thermal-appropriate gain/offset augmentation):
a genuine hotspot is still detected when the image is re-rendered with a different gain / offset / gamma / blur / JPEG, a brightness-driven false positive is not.
Each image is rendered K ways (identity + 7 thermal-appropriate perturbations, black background kept black), the detector is run on all views, and every detection of the
identity view is scored by votes = number of views (incl. itself) that contain a hotspot with IoU >= 0.5.

  eval   labelled held-out (--splits/--fold), model trained without it: for the original images and for the labelled stress variant (p1-p99 stretch + JPEG90 round trip),
         report AUC of votes for 'detection is a TP', and hotspot P/R/F1 before / after keeping only detections with votes >= v
  test   A-model detections on the grey-converted test images, re-ranked by (votes, conf); candidates keep the top-N (354 = 410 anomalies incl. 56 cracks, F1_TEXT needs >= ~340)

    python scripts/pipeline/consistency_filter.py eval --weights outputs/checkpoints/IRd35_base/weights/best.pt --splits data/processed/splits_dense35.json
    python scripts/pipeline/consistency_filter.py test --weights outputs/checkpoints/IR_f1_640_scale065/weights/best.pt
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from sklearn.metrics import roc_auc_score
from ultralytics import YOLO

sys.path.insert(0, "scripts/analysis")
from roundtrip_stress import roundtrip  # noqa: E402

from pvdefect.datasets.labelme import load_train  # noqa: E402
from pvdefect.evaluation.proxy_metric import score  # noqa: E402
from pvdefect.inference.polygon import simplify  # noqa: E402
from pvdefect.inference.postprocess import polygon_nms  # noqa: E402
from pvdefect.inference.yolo_predict import predict_chunked  # noqa: E402


def views(g):
    """Identity + thermal-appropriate re-renderings of one grey image (uint8, black stays 0)."""
    m = g > 5; gf = g.astype(np.float32); out = [("identity", g)]
    def fin(x): x = np.clip(x, 0, 255).astype(np.uint8); x[~m] = 0; return x
    out += [("gamma0.7", fin(255 * (gf / 255) ** 0.7)), ("gamma1.4", fin(255 * (gf / 255) ** 1.4)), ("gain0.8", fin(gf * 0.8 + 20)), ("gain1.2", fin(gf * 1.2 - 20))]
    if m.sum() > 50: lo, hi = np.percentile(g[m], 2), np.percentile(g[m], 98); out.append(("stretch", fin((gf - lo) / max(hi - lo, 1) * 255)))
    else: out.append(("stretch", g))
    out.append(("blur", fin(cv2.GaussianBlur(gf, (0, 0), 1.2)))); out.append(("jpeg60", cv2.imdecode(cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 60])[1], 0)))
    return out


def detect(model, paths, conf, dev):
    names = model.names; res = []
    for r in predict_chunked(model, paths, conf=conf, imgsz=640, device=dev, retina_masks=True, batch=8):
        cand = {}
        if r.masks is not None:
            for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if len(xy) >= 3: cand.setdefault(names[int(c)], ([], []))[0].append(np.asarray(xy, np.float32)); cand[names[int(c)]][1].append(float(cf))
        objs = []
        for label, (polys, scores) in cand.items():
            for i in polygon_nms(polys, scores, 0.5, 0.8): objs.append({"label": label, "points": simplify(polys[i], 0.02).tolist(), "conf": scores[i]})
        res.append(objs)
    return res


def vote(per_view):
    """per_view: list over views of detection lists (same image). Returns the identity view's objects with 'votes'."""
    ref = per_view[0]; others = [[Polygon(o["points"]).buffer(0) for o in v if o["label"] == "hotspot"] for v in per_view[1:]]
    for o in ref:
        if o["label"] != "hotspot": continue
        P = Polygon(o["points"]).buffer(0); o["votes"] = 1 + sum(any(P.intersects(q) and P.intersection(q).area / max(P.union(q).area, 1e-9) >= 0.5 for q in v) for v in others)
    return ref


def run(model, grey_images, tmpdir, conf, dev):
    """grey_images: {key: uint8 grey}. Returns ({key: identity detections with votes}, number of views)."""
    tmp = Path(tmpdir); tmp.mkdir(parents=True, exist_ok=True); keys = list(grey_images); vnames = []
    fname = lambda n, k: str(tmp / f"{n}_{k.replace('/', '_')}.png")
    for k in keys:
        vs = views(grey_images[k]); vnames = [n for n, _ in vs]
        for n, v in vs: cv2.imwrite(fname(n, k), v)
    per = {k: [] for k in keys}
    for vn in vnames:
        for k, objs in zip(keys, detect(model, [fname(vn, k) for k in keys], conf, dev)): per[k].append(objs)
        print(f"  view {vn} done", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return {k: vote(per[k]) for k in keys}, len(vnames)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["eval", "test"]); ap.add_argument("--weights", required=True); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--device", default="0")
    ap.add_argument("--splits", default="data/processed/splits_dense35.json"); ap.add_argument("--fold", type=int, default=1); ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--base", default="outputs/submissions/uploaded/final_official_A_gray_c0.25.json"); ap.add_argument("--reuse", action="store_true"); ap.add_argument("--n-keep", type=int, nargs="+", default=[354, 500]); a = ap.parse_args(); model = YOLO(a.weights)
    if a.mode == "eval":
        sp = json.load(open(a.splits)); fo = dict(zip(sp["ids"], sp["fold"])); val = [s for s in load_train(a.train_root, "IR") if fo[s.sample_id] == a.fold]
        gt = {s.sample_id: [{"label": sh.label, "points": sh.points.tolist()} for sh in s.shapes] for s in val}
        for ti, (tag, fn) in enumerate((("原圖", lambda g: g), ("拉伸+JPEG 往返", lambda g: cv2.cvtColor(roundtrip(g, True, 90), cv2.COLOR_BGR2GRAY)))):
            imgs = {s.sample_id: fn(cv2.imread(str(s.image_path), 0)) for s in val}; det, nv = run(model, imgs, f"data/cache/consistency_eval{ti}", a.conf, f"{a.device}")
            hs = [(k, o) for k, v in det.items() for o in v if o["label"] == "hotspot"]; tp = []
            for k, o in hs:
                P = Polygon(o["points"]).buffer(0); g = [Polygon(x["points"]).buffer(0) for x in gt[k] if x["label"] == "hotspot"]; tp.append(any(P.intersects(q) and P.intersection(q).area / max(P.union(q).area, 1e-9) >= 0.5 for q in g))
            votes = np.array([o["votes"] for _, o in hs]); tp = np.array(tp); print(f"\n[{tag}] 偵測 {len(hs)} 個（真值 {sum(1 for v in gt.values() for x in v if x['label'] == 'hotspot')}）：TP {tp.sum()}、FP {(~tp).sum()} | 票數（最多 {nv}）：TP 中位數 {np.median(votes[tp]):.0f}、FP 中位數 {np.median(votes[~tp]) if (~tp).any() else float('nan'):.0f} | 票數對 TP 的 AUC {roc_auc_score(tp, votes) if 0 < tp.sum() < len(tp) else float('nan'):.3f} | 原始信心對 TP 的 AUC {roc_auc_score(tp, [o['conf'] for _, o in hs]) if 0 < tp.sum() < len(tp) else float('nan'):.3f}")
            for v in range(1, nv + 1):
                pred = {k: [o for o in objs if o["label"] == "solar_panel" or (o["label"] == "hotspot" and o["votes"] >= v and o["conf"] >= 0.5)] for k, objs in det.items()}
                h = score(pred, gt, iou_thr=0.5, classes=("hotspot",))["per_class"]["hotspot"]
                top = {int(id(o)) for _, o in sorted(((k, o) for k, v_ in det.items() for o in v_ if o["label"] == "hotspot"), key=lambda t: -t[1]["conf"])[:h["n_pred"]]}  # control: same count, ranked by confidence only
                ctl = {k: [o for o in objs if o["label"] == "solar_panel" or id(o) in top] for k, objs in det.items()}; c = score(ctl, gt, iou_thr=0.5, classes=("hotspot",))["per_class"]["hotspot"]
                print(f"   votes>={v}（且信心>=0.5）: 預測 {h['n_pred']:4d} | P {h['precision']:.2f} R {h['recall']:.2f} F1 {h['f1']:.2f} || 對照（同數量只看信心）P {c['precision']:.2f} R {c['recall']:.2f} F1 {c['f1']:.2f}")
    else:
        base = json.load(open(a.base)); keys = sorted(k for k in base if "/IR/" in k); reason = next(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot")
        dpath = Path("outputs/experiments/consistency_test_det.json")
        if a.reuse and dpath.exists(): det = json.load(open(dpath)); nv = 8
        else:
            imgs = {k: cv2.imread(f"data/processed/test_ir_gray/{k}", 0) for k in keys}; det, nv = run(model, imgs, "data/cache/consistency_test", a.conf, a.device); json.dump(det, open(dpath, "w"))
        allh = sorted([(o["votes"], o["conf"], k, o) for k, v in det.items() for o in v if o["label"] == "hotspot"], key=lambda t: (-t[0], -t[1]))
        hist = np.bincount([t[0] for t in allh], minlength=nv + 1)[1:]; print(f"test：A 模型 conf>={a.conf} 的 hotspot {len(allh)} 個，票數分布（1..{nv} 票）:", hist.tolist(), flush=True)
        n_crack = sum(o["label"] == "crack" for v in base.values() for o in v); iou = lambda x, y: x.intersection(y).area / max(x.union(y).area, 1e-9); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
        col_keys = [k for k in keys if k in cols]; grey_keys = [k for k in keys if k not in cols]

        def emit(name, sel):
            out = {k: v for k, v in base.items() if "/IR/" not in k}  # EO part of #11 unchanged
            for k in keys: out[k] = [{"label": "solar_panel", "points": o["points"]} for o in base[k]]  # every IR polygon of #11 back to a panel; chosen hotspots are put on top
            for vt, cf, k, o in sel:
                P = Polygon(o["points"]).buffer(0); out[k] = [x for x in out[k] if iou(Polygon(x["points"]).buffer(0), P) < 0.5]; out[k].append({"label": "hotspot", "points": o["points"], "reason": reason})
            nh = sum(o["label"] == "hotspot" for k, v in out.items() if "/IR/" in k for o in v); nc = sum(o["label"] == "hotspot" for k, v in out.items() if k in cols for o in v)
            tmp = f"outputs/predictions/det_consistency_{name}.json"; json.dump(out, open(tmp, "w"), ensure_ascii=False); cand = f"outputs/submissions/candidates/final_official_consistency_{name}.json"
            r = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", tmp, "--out", cand], capture_output=True, text=True)
            print(f"{name}: hotspot {nh}（偽彩色圖 {nc} = {nc / len(col_keys):.2f}/張，灰階圖 {nh - nc} = {(nh - nc) / len(grey_keys):.2f}/張）+ crack {n_crack} = 異常 {nh + n_crack} | 官方檢查 exit {r.returncode} -> {cand}", flush=True)
        for n_keep in a.n_keep: emit(f"top{n_keep}", allh[:n_keep])
        # rate matching: grey images keep #11's hotspots; false-colour images keep only as many per image as the grey ones have (assumes equal hotspot prevalence in both subsets)
        n_grey = sum(1 for t in allh if t[2] in grey_keys); K = round(n_grey / len(grey_keys) * len(col_keys)); grey_sel = [t for t in allh if t[2] in grey_keys]
        emit(f"ratematch_votes{K}", grey_sel + sorted([t for t in allh if t[2] in col_keys], key=lambda t: (-t[0], -t[1]))[:K])
        emit(f"ratematch_conf{K}", grey_sel + sorted([t for t in allh if t[2] in col_keys], key=lambda t: -t[1])[:K])

if __name__ == "__main__":
    main()
