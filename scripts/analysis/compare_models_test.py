"""Side-by-side IR predictions of several models on the same fixed set of test images (grey-converted input, hotspot conf 0.1, panel conf 0.5).

The default image set is the one used in every earlier comparison (5 false-colour + 5 grey), so figures are comparable across experiments.
Output (local only, contains competition images): <out>/compare_<tag>_falsecolour.jpg and ..._grey.jpg, plus a per-image hotspot count table.

    python scripts/analysis/compare_models_test.py --tag yolo26 --models IR_f1_640_transplantv3big_flipud=v3big IR_f1_640_transplantv3big_yolo26s_flipud=yolo26s
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis")
from consistency_filter import detect  # noqa: E402
from visualize_test_ir import draw, header  # noqa: E402

DEFAULT = ("293", "151", "335", "625", "065", "075", "595", "099", "432", "667")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True, help="checkpoint_name=label"); ap.add_argument("--tag", required=True)
    ap.add_argument("--images", nargs="+", default=list(DEFAULT)); ap.add_argument("--device", default="0"); ap.add_argument("--out", default="outputs/experiments/test_ir_vis_compare"); a = ap.parse_args()
    cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); pick = [f"test/IR/image/test_{i}.jpg" for i in a.images]
    ms = [m.split("=") for m in a.models]; thr = {}
    for m in ms:  # optional per-model hotspot confidence floor: ckpt=label@0.648
        if "@" in m[1]: m[1], t = m[1].split("@"); thr[m[1]] = float(t)
    dets = {lab: dict(zip(pick, detect(YOLO(f"outputs/checkpoints/{ck}/weights/best.pt"), [f"data/processed/test_ir_gray/{k}" for k in pick], 0.1, a.device))) for ck, lab in ms}
    rows, table = [], []
    for k in pick:
        g = cv2.imread(f"data/processed/test_ir_gray/{k}"); kind = "false-colour" if k in cols else "grey"; cells, cnt = [], []
        for _, lab in ms:
            objs = [o for o in dets[lab][k] if (o["label"] == "hotspot" and o["conf"] >= thr.get(lab, 0.0)) or (o["label"] != "hotspot" and o["conf"] >= 0.5)]; hs = [o for o in objs if o["label"] == "hotspot"]; cnt.append(len(hs))
            t = f"{Path(k).stem} ({kind}) {lab}: {len(hs)}" if lab == ms[0][1] else f"{lab}: {len(hs)}"
            cells.append(header(draw(g, [{"label": o["label"], "points": o["points"]} for o in objs], [o["conf"] for o in hs]), t))
        rows.append(np.hstack([c if i == 0 else np.hstack([np.full((c.shape[0], 6, 3), 255, np.uint8), c]) for i, c in enumerate(cells)])); table.append((Path(k).stem, kind, cnt))
    w = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 8, 0, w - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); fc = [r for r, t in zip(rows, table) if t[1] == "false-colour"]; gr = [r for r, t in zip(rows, table) if t[1] == "grey"]
    for name, part in (("falsecolour", fc), ("grey", gr)):
        if part: cv2.imwrite(str(out / f"compare_{a.tag}_{name}.jpg"), np.vstack(part), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("models:", [lab for _, lab in ms]); [print(" ", *t) for t in table]


if __name__ == "__main__":
    main()
