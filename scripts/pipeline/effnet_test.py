"""Train the EfficientNet-B0 panel classifier on ALL training data (grey + rt_rand + colour_rand) and apply it to the test panels.

Candidate polygons = every IR polygon of --base (YOLO panels + its own hotspots). Each is rectified from (a) the grey-converted test image and
(b) the colour test image (real false-colour files as is, grey files coloured forward); the two logits are averaged. Per image only the best-scoring
polygon becomes a hotspot (96% of training hotspot images have exactly one), if its probability >= thr; the rest are solar_panel.

    python scripts/pipeline/effnet_test.py --base outputs/submissions/uploaded/final_official_A_gray_c0.25.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis")
from effnet_hotspot import build, crop_colour, crop_grey, score, to_tensor, train  # noqa: E402
from panel_roi import quad_of  # noqa: E402

from pvdefect.datasets.labelme import load_train  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--device", default="0"); ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--weights", default="outputs/checkpoints/effnet_b0_hotspot_all.pt"); ap.add_argument("--out-prefix", default="outputs/predictions/det_effnet")
    ap.add_argument("--thr", type=float, nargs="+", default=[0.9, 0.5, 0.1]); a = ap.parse_args(); dev = f"cuda:{a.device}"
    items = load_train("data/raw/9_16_train_set/train", "IR"); rng = np.random.default_rng(0); wp = Path(a.weights)
    if wp.exists():
        m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1).to(dev); m.load_state_dict(torch.load(wp, map_location=dev)); m.eval()
    else:
        X, Y, _ = build(items, ["orig", "rt_rand", "colour_rand"], 10, 3, rng, False); Xa = np.concatenate([X[v] for v in X]); Ya = np.concatenate([Y] * 3)
        print(f"train crops {len(Xa)} ({int(Ya.sum())} positive)", flush=True); m = train("all-data aug", Xa, Ya, dev, a.steps); wp.parent.mkdir(parents=True, exist_ok=True); torch.save(m.state_dict(), wp); del Xa, X
    base = json.loads(Path(a.base).read_text(encoding="utf-8")); reason = next(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot"); S = {}
    for k, objs in base.items():
        if "/IR/" not in k or not objs: continue
        g = cv2.imread(f"data/processed/test_ir_gray/{k}", 0); c = cv2.imread(f"data/processed/test_ir_colour/{k}"); qs = [quad_of(o["points"]) for o in objs]
        lg = score(m, np.stack([crop_grey(g, q) for q in qs]), dev); lc = score(m, np.stack([crop_colour(c, q) for q in qs]), dev); S[k] = (lg + lc) / 2
    json.dump({k: v.tolist() for k, v in S.items()}, open(a.out_prefix + "_scores.json", "w"))
    best = np.array([v.max() for v in S.values()]); print("per-image best logit percentiles (10/50/90):", np.round(np.percentile(best, [10, 50, 90]), 2).tolist(), flush=True)
    for t in a.thr:
        out = {}; n = 0
        for key, v in base.items():
            if "/IR/" not in key or key not in S: out[key] = v; continue
            i = int(np.argmax(S[key])); hot = 1 / (1 + np.exp(-S[key][i])) >= t
            out[key] = [({"label": "hotspot", "points": o["points"], "reason": reason} if (hot and j == i) else {"label": "solar_panel", "points": o["points"]}) for j, o in enumerate(v)]; n += int(hot)
        p = f"{a.out_prefix}_top1_p{t}.json"; Path(p).write_text(json.dumps(out, ensure_ascii=False)); print(f"top-1 per image, prob >= {t}: {n} hotspots -> {p}", flush=True)


if __name__ == "__main__":
    main()
