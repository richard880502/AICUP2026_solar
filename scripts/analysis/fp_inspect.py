"""What do the YOLO hotspot false positives look like? (labelled held-out dense scene group 35, baseline model, stretch+JPEG round-trip input)

For every predicted hotspot (conf >= 0.5) decide TP/FP by IoU>=0.5 with a GT hotspot; compare brightness statistics of the predicted panel (relative to the other panels of the
same image) for TP, FP and ordinary panels; save a montage of FPs and TPs (outputs/experiments/fp_examples.jpg, contains competition images: not committed).
"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO
sys.path.insert(0, "scripts/analysis")
from roundtrip_stress import roundtrip
from pvdefect.datasets.labelme import load_train
from pvdefect.inference.polygon import simplify
from pvdefect.inference.postprocess import polygon_nms
from pvdefect.inference.yolo_predict import predict_chunked

sp = json.load(open("data/processed/splits_dense35.json")); fo = dict(zip(sp["ids"], sp["fold"])); val = [s for s in load_train("data/raw/9_16_train_set/train", "IR") if fo[s.sample_id] == 1]
model = YOLO("outputs/checkpoints/IRd35_base/weights/best.pt"); names = model.names; d = Path("data/cache/fp_inspect"); d.mkdir(parents=True, exist_ok=True); paths = []; imgs = {}
for s in val:
    g = cv2.imread(str(s.image_path), 0); im = roundtrip(g, True, 90); p = d / f"{s.sample_id}.png"; cv2.imwrite(str(p), im); paths.append(str(p)); imgs[s.sample_id] = im
rows = []
for s, r in zip(val, predict_chunked(model, paths, conf=0.5, imgsz=640, device="1", retina_masks=True, batch=4)):
    gt = [Polygon(sh.points).buffer(0) for sh in s.shapes if sh.label == "hotspot"]; g = cv2.cvtColor(imgs[s.sample_id], cv2.COLOR_BGR2GRAY).astype(np.float32); allp = [sh for sh in s.shapes if sh.label in ("solar_panel", "hotspot")]
    def stat(poly):
        m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(poly)).astype(np.int32)], 1); v = g[m.astype(bool)]
        return (float(v.mean()), float(np.percentile(v, 95)), float(v.std())) if v.size > 5 else (0, 0, 0)
    imgmean = np.median([stat(sh.points)[0] for sh in allp]); cand = {}
    if r.masks is not None:
        for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            if len(xy) >= 3 and names[int(c)] == "hotspot": cand.setdefault("h", ([], []))[0].append(np.asarray(xy, np.float32)); cand["h"][1].append(float(cf))
    for i in (polygon_nms(*cand["h"], 0.5, 0.8) if cand else []):
        pg = simplify(cand["h"][0][i], 0.02); P = Polygon(pg).buffer(0); tp = any(q.intersects(P) and q.intersection(P).area / max(q.union(P).area, 1e-9) >= 0.5 for q in gt); m, p95, sd = stat(pg)
        rows.append({"id": s.sample_id, "tp": tp, "rel_mean": m - imgmean, "rel_p95": p95 - imgmean, "std": sd, "pts": pg.tolist(), "conf": cand["h"][1][i]})
    for sh in allp:
        if sh.label == "solar_panel": m, p95, sd = stat(sh.points); rows.append({"id": s.sample_id, "tp": None, "rel_mean": m - imgmean, "rel_p95": p95 - imgmean, "std": sd})
tp = [r for r in rows if r["tp"] is True]; fp = [r for r in rows if r["tp"] is False]; nm = [r for r in rows if r["tp"] is None]
print(f"預測的 hotspot {len(tp) + len(fp)} 個：TP {len(tp)}、FP {len(fp)}（真值 77）")
for n, g in (("TP（真的 hotspot）", tp), ("FP（誤報）", fp), ("一般正常面板", nm)):
    print(f"{n:18s} n={len(g):5d} | 面板平均亮度 − 同圖中位數 {np.median([r['rel_mean'] for r in g]):6.1f} | 面板 p95 亮度 − 同圖中位數 {np.median([r['rel_p95'] for r in g]):6.1f} | 面板內 std {np.median([r['std'] for r in g]):5.1f}")
rng = np.random.default_rng(0); sel = [("TP", r) for r in rng.permutation(tp)[:6]] + [("FP", r) for r in rng.permutation(fp)[:10]]; tiles = []
for lab, r in sel:
    im = imgs[r["id"]].copy(); p = np.array(r["pts"]); x0, y0 = p.min(0); x1, y1 = p.max(0); c = ((x0 + x1) / 2, (y0 + y1) / 2); R = max(x1 - x0, y1 - y0) * 1.8 + 10
    bx0, by0 = int(max(c[0] - R, 0)), int(max(c[1] - R, 0)); bx1 = int(min(c[0] + R, im.shape[1])); by1 = int(min(c[1] + R, im.shape[0])); cv2.polylines(im, [p.astype(np.int32)], True, (0, 0, 255), 1)
    t = cv2.resize(im[by0:by1, bx0:bx1], (220, 220), interpolation=cv2.INTER_CUBIC); cv2.putText(t, f"{lab} conf {r['conf']:.2f}", (3, 14), 0, 0.45, (0, 255, 255) if lab == "FP" else (0, 255, 0), 1); tiles.append(t)
while len(tiles) % 4: tiles.append(np.zeros((220, 220, 3), np.uint8))
cv2.imwrite("outputs/experiments/fp_examples.jpg", np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
