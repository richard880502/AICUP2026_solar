"""Per-image top-K hotspot selection (structural prior: 96% of training hotspot images have exactly ONE hotspot).

Runs an IR YOLO on the (grey-converted) test images with a low hotspot confidence, keeps for every image only the K most confident hotspot
polygons whose confidence >= --min-conf, relabels the rest as solar_panel, and merges the result with the EO part of --base.

    python scripts/pipeline/topk_hotspot.py --weights <IR best.pt> --base outputs/submissions/uploaded/final_official_A_gray_c0.25.json --k 1 --min-conf 0.25 --out outputs/predictions/det_top1.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from pvdefect.inference.polygon import simplify
from pvdefect.inference.postprocess import polygon_nms
from pvdefect.inference.yolo_predict import predict_chunked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True), ap.add_argument("--base", required=True), ap.add_argument("--out", required=True)
    ap.add_argument("--test-root", default="data/processed/test_ir_gray"), ap.add_argument("--k", type=int, nargs="+", default=[1, 2]), ap.add_argument("--min-conf", type=float, nargs="+", default=[0.25, 0.1])
    ap.add_argument("--device", default="0"), ap.add_argument("--cache", default=None)
    a = ap.parse_args(); base = json.loads(Path(a.base).read_text(encoding="utf-8")); keys = sorted(k for k in base if "/IR/" in k)
    reason = next(o["reason"] for k in keys for o in base[k] if o["label"] == "hotspot"); model = YOLO(a.weights); names = model.names; det = {}
    for k, r in zip(keys, predict_chunked(model, [str(Path(a.test_root) / k) for k in keys], conf=0.03, imgsz=640, device=a.device, retina_masks=True, batch=4)):
        cand = {}
        if r.masks is not None:
            for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                if len(xy) >= 3: cand.setdefault(names[int(c)], ([], []))[0].append(np.asarray(xy, np.float32)); cand[names[int(c)]][1].append(float(cf))
        objs = []
        for label, (polys, scores) in cand.items():
            thr = 0.5 if label == "solar_panel" else 0.03
            for i in polygon_nms(polys, scores, 0.5, 0.8):
                if scores[i] >= thr: objs.append({"label": label, "points": simplify(polys[i], 0.02).tolist(), "conf": scores[i]})
        det[k] = objs
    for kk in a.k:
        for mc in a.min_conf:
            out = {}
            for key, v in base.items():
                if "/IR/" not in key: out[key] = v; continue
                hs = sorted([o for o in det[key] if o["label"] == "hotspot" and o["conf"] >= mc], key=lambda o: -o["conf"])[:kk]; hid = {id(o) for o in hs}
                objs = [{"label": o["label"], "points": o["points"]} for o in det[key] if o["label"] == "solar_panel" and not any(
                    __import__("shapely.geometry", fromlist=["Polygon"]).Polygon(o["points"]).buffer(0).intersection(__import__("shapely.geometry", fromlist=["Polygon"]).Polygon(h["points"]).buffer(0)).area > 0.5 * __import__("shapely.geometry", fromlist=["Polygon"]).Polygon(o["points"]).buffer(0).area for h in hs)]
                objs += [{"label": "hotspot", "points": o["points"], "reason": reason} for o in hs]; out[key] = objs
            n = sum(o["label"] == "hotspot" for k2, v in out.items() if "/IR/" in k2 for o in v); im = sum(any(o["label"] == "hotspot" for o in v) for k2, v in out.items() if "/IR/" in k2)
            p = a.out.replace(".json", f"_k{kk}_c{mc}.json"); Path(p).write_text(json.dumps(out, ensure_ascii=False)); print(f"top-{kk} 信心>={mc}: hotspot {n} 個 ({im} 張) -> {p}")


if __name__ == "__main__":
    main()
