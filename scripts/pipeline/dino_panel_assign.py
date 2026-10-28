"""Pixel-level hotspot map (frozen DINOv3 + conv head, trained with whole-panel hotspot masks) -> pick the YOLO panel that contains it.

For every IR test image (grey-converted) the head gives P(hotspot) per pixel; every polygon of --base (YOLO panels + its own hotspots) gets
score = mean P inside it; per image only the top-K polygons with score >= thr become hotspot (96% of training hotspot images have ONE hotspot).

    python scripts/pipeline/dino_panel_assign.py --head dino_head_vitb_f1 --base outputs/submissions/uploaded/final_official_A_gray_c0.25.json --out outputs/predictions/det_dinoassign.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dino_seg import Dino, Head, predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--head", required=True), ap.add_argument("--base", required=True), ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="dinov3-vitb16-pretrain-lvd1689m"), ap.add_argument("--models-dir", default="/tmp2/richard/models/dinov3")
    ap.add_argument("--test-root", default="data/processed/test_ir_gray"), ap.add_argument("--device", default="1")
    ap.add_argument("--k", type=int, nargs="+", default=[1]), ap.add_argument("--thr", type=float, nargs="+", default=[0.3, 0.15, 0.05])
    a = ap.parse_args(); dev = f"cuda:{a.device}"; ck = torch.load(f"outputs/checkpoints/{a.head}.pt", map_location=dev)
    enc = Dino(f"{a.models_dir}/{a.model}", dev); head = Head(ck["dim"]).to(dev); head.load_state_dict(ck["head"]); head.eval()
    base = json.loads(Path(a.base).read_text(encoding="utf-8")); reason = next(o["reason"] for k, v in base.items() if "/IR/" in k for o in v if o["label"] == "hotspot")
    scores = {}
    for k, objs in base.items():
        if "/IR/" not in k or not objs: continue
        im = cv2.cvtColor(cv2.imread(str(Path(a.test_root) / k)), cv2.COLOR_BGR2RGB)
        with torch.no_grad(): pr = predict(enc, head, [im], ck["up"], dev)[0, 2].cpu().numpy()
        sc = []
        for o in objs:
            m = np.zeros(pr.shape, np.uint8); cv2.fillPoly(m, [np.round(np.array(o["points"])).astype(np.int32)], 1); m = m.astype(bool); sc.append(float(pr[m].mean()) if m.any() else 0.0)
        scores[k] = sc
    for kk in a.k:
        for t in a.thr:
            out = {}
            for key, v in base.items():
                if "/IR/" not in key or key not in scores: out[key] = v; continue
                order = [i for i in np.argsort(-np.array(scores[key]))[:kk] if scores[key][i] >= t]
                out[key] = [({"label": "hotspot", "points": o["points"], "reason": reason} if i in order else {"label": "solar_panel", "points": o["points"]}) for i, o in enumerate(v)]
            n = sum(o["label"] == "hotspot" for k2, v in out.items() if "/IR/" in k2 for o in v); im = sum(any(o["label"] == "hotspot" for o in v) for k2, v in out.items() if "/IR/" in k2)
            p = a.out.replace(".json", f"_k{kk}_t{t}.json"); Path(p).write_text(json.dumps(out, ensure_ascii=False)); print(f"top-{kk} 分數>={t}: hotspot {n} 個 ({im} 張) -> {p}")
    json.dump(scores, open(a.out.replace(".json", "_scores.json"), "w"))


if __name__ == "__main__":
    main()
