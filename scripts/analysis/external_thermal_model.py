"""Probe an EXTERNAL pretrained thermal defect detector (avinashreddy09/solar-defect-models, thermal_yolov8n_best.pt: YOLOv8n trained on ThermoSolar-PV, 8 classes such as
Single_Hotspot / Multi_Hotspot / Single_Diode / Bypassed_Substring ...) as an independent hotspot signal.  Nothing is trained; the model never saw this contest's data.

  train   map every box to the labelled train panels (box centre inside the panel polygon): per-panel score = max box confidence (all classes, and hotspot-like classes only); AUROC vs real labels
  test    same mapping onto the #25 polygons; agreement with #29 (top-746), domain shares, and AUROC vs the Claude judgments of the viewed pool tiles (evaluation only)
Output scores are written as outputs/predictions/panel_cls_ext_thermal.npz (same row order as data/cache/panel_cls/test.npz) so analysis/proxy_eval.py can read them.

    python scripts/analysis/external_thermal_model.py --device 1
"""
import argparse
import json
import sys

import cv2
import numpy as np
from shapely.geometry import Point, Polygon

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
W = "data/external/solar-defect-models/thermal_yolov8n_best.pt"


def panel_scores(model, paths, polys_per_img, conf, device, hot_ids, imgsz):
    """returns two arrays per image: max conf over all classes / over hot-like classes, per polygon; plus class counts."""
    out_all, out_hot, cls_count = [], [], {}
    for b in range(0, len(paths), 16):
        for r, polys in zip(model.predict(paths[b:b + 16], conf=conf, imgsz=imgsz, device=device, verbose=False), polys_per_img[b:b + 16]):
            P = [Polygon(p).buffer(0) for p in polys]; sa = np.zeros(len(P)); sh = np.zeros(len(P))
            if r.boxes is not None:
                for (x0, y0, x1, y1), c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy()):
                    cls_count[model.names[c]] = cls_count.get(model.names[c], 0) + 1; pt = Point((x0 + x1) / 2, (y0 + y1) / 2)
                    for j, p in enumerate(P):
                        if p.contains(pt): sa[j] = max(sa[j], cf); sh[j] = max(sh[j], cf) if c in hot_ids else sh[j]; break
            out_all.append(sa); out_hot.append(sh)
    return out_all, out_hot, cls_count


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="1"); ap.add_argument("--conf", type=float, default=0.01); ap.add_argument("--imgsz", type=int, default=640); a = ap.parse_args()
    from sklearn.metrics import roc_auc_score
    from ultralytics import YOLO
    m = YOLO(W); print("classes:", m.names); hot_ids = {i for i, n in m.names.items() if "hotspot" in n.lower() or "diode" in n.lower()}
    from pvdefect.datasets.labelme import load_train
    items = [s for s in load_train("data/raw/9_16_train_set/train", "IR")]; tp, tpoly, tlab = [], [], []
    for s in items:
        P = [sh for sh in s.shapes if sh.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(sh.points, np.float32)) >= 150]
        if P: tp.append(str(s.image_path)); tpoly.append([np.asarray(sh.points) for sh in P]); tlab.append([int(sh.label == "hotspot") for sh in P])
    sa, sh, cc = panel_scores(m, tp, tpoly, a.conf, a.device, hot_ids, a.imgsz); y = np.concatenate(tlab); sa = np.concatenate(sa); sh = np.concatenate(sh)
    print(f"TRAIN ({len(tp)} images, {len(y)} panels, {y.sum()} hotspots): AUROC all-classes {roc_auc_score(y, sa):.3f} | hot-like classes {roc_auc_score(y, sh):.3f} | panels with any box {np.mean(sa > 0):.1%} | class counts {cc}")
    z = np.load("data/cache/panel_cls/test.npz", allow_pickle=True); rows = json.loads(str(z["rows"])); sub = json.load(open("outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"))
    keys = sorted({r["key"] for r in rows}); by = {k: [r for r in rows if r["key"] == k] for k in keys}
    ea, eh, cc2 = panel_scores(m, [f"data/processed/test_ir_gray/{k}" for k in keys], [[np.asarray(sub[k][r["obj"]]["points"]) for r in by[k]] for k in keys], a.conf, a.device, hot_ids, a.imgsz)
    idx = {(r["key"], r["obj"]): i for i, r in enumerate(rows)}; pa = np.zeros(len(rows)); ph = np.zeros(len(rows))
    for k, va, vh in zip(keys, ea, eh):
        for r, x1, x2 in zip(by[k], va, vh): pa[idx[(k, r["obj"])]] = x1; ph[idx[(k, r["obj"])]] = x2
    dom = np.array([r["domain"] for r in rows]); print(f"TEST panels with any box: {np.mean(pa > 0):.1%} (false-colour {np.mean(pa[dom == 'false-colour'] > 0):.1%}, grey {np.mean(pa[dom == 'grey'] > 0):.1%}) | class counts {cc2}")
    np.savez_compressed("outputs/predictions/panel_cls_ext_thermal.npz", p=pa + 1e-6 * np.arange(len(pa))[::-1] * 0, rows=json.dumps(rows)); np.savez_compressed("outputs/predictions/panel_cls_ext_thermal_hot.npz", p=ph, rows=json.dumps(rows))


if __name__ == "__main__":
    main()
