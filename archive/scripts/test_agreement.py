"""Label-free diagnostic on the test set: do independent EO (crack) and IR (hotspot) detectors agree?

In the training GT, 83% of EO-crack images also have an IR hotspot (same scene id). If the models
find the same real defects on test, their per-image detections should co-occur at a similar rate,
and lowering the confidence threshold should raise agreement if true defects are being missed.
Saves per-image max confidences so thresholds can be swept offline.

    python scripts/test_agreement.py --eo-weights ... --ir-weights ... --device 1
"""
import argparse
import re
from pathlib import Path

import numpy as np
from ultralytics import YOLO

from pvdefect.datasets.labelme import test_keys
from pvdefect.inference.yolo_predict import predict_chunked


def max_conf(weights: str, label: str, paths: list[str], imgsz: int, device: str) -> np.ndarray:
    model = YOLO(weights)
    cls = [k for k, v in model.names.items() if v == label][0]
    out = []
    for r in predict_chunked(model, paths, conf=0.02, imgsz=imgsz, device=device, retina_masks=False, batch=4):
        c = r.boxes.conf.cpu().numpy()[r.boxes.cls.cpu().numpy() == cls] if r.boxes is not None else []
        out.append(float(max(c)) if len(c) else 0.0)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-root", default="data/raw/9_30_test_set")
    ap.add_argument("--eo-weights", required=True)
    ap.add_argument("--ir-weights", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="data/processed/test_maxconf.npz")
    a = ap.parse_args()

    keys = test_keys(a.test_root)
    ids = lambda m: sorted(re.search(r"(test_\d+)", k).group(1) for k in keys if f"/{m}/" in k)
    eo_ids, ir_ids = ids("EO"), ids("IR")
    assert eo_ids == ir_ids
    p = lambda m: [str(Path(a.test_root) / f"test/{m}/image/{i}.jpg") for i in eo_ids]
    crack = max_conf(a.eo_weights, "crack", p("EO"), 960, a.device)
    hot = max_conf(a.ir_weights, "hotspot", p("IR"), 640, a.device)
    np.savez(a.out, ids=np.array(eo_ids), crack=crack, hotspot=hot)

    print("thr  | EO-crack imgs | IR-hotspot imgs | both | P(hot|crack) | P(crack|hot)   [train GT: 83% / 50%]")
    for t in (0.9, 0.75, 0.5, 0.25, 0.1, 0.05):
        e, h = crack >= t, hot >= t
        both = int((e & h).sum())
        print(f"{t:4.2f} | {int(e.sum()):13d} | {int(h.sum()):15d} | {both:4d} | {both / max(e.sum(), 1):11.0%} | {both / max(h.sum(), 1):11.0%}")


if __name__ == "__main__":
    main()
