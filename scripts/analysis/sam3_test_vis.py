"""A few test predictions of SAM 3 (zero-shot text prompt 'solar panel') next to the YOLO panels of the current best submission.
Runs in the SAM 3 environment (python 3.12).  Left: YOLO panels (green).  Right: SAM 3 masks, score >= 0.3 yellow, 0.05-0.3 cyan.
Output (local only, competition images): outputs/experiments/test_ir_vis_compare/sam3_vs_yolo_test.jpg"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

SUB = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv3big_flipud_c0.1.json"
IMGS = [("IR", f"test/IR/image/test_{i}.jpg") for i in ("075", "595", "293")] + [("EO", f"test/EO/image/test_{i}.jpg") for i in ("267", "435", "317")]


def main():
    sub = json.load(open(SUB)); model = build_sam3_image_model(checkpoint_path="/tmp2/richard/sam3_work/weights/sam3.pt", load_from_HF=False, device="cuda"); proc = Sam3Processor(model, device="cuda", confidence_threshold=0.05); rows = []
    for mod, k in IMGS:
        path = f"data/processed/test_ir_gray/{k}" if mod == "IR" else f"data/raw/9_30_test_set/{k}"
        bgr = cv2.imread(path); pil = Image.open(path).convert("RGB")
        with torch.autocast("cuda", dtype=torch.bfloat16): out = proc.set_text_prompt(state=proc.set_image(pil), prompt="solar panel")
        masks = out["masks"].detach().float().cpu().numpy(); masks = masks.squeeze(1) if masks.ndim == 4 else masks; scores = out["scores"].detach().float().cpu().numpy()
        L = bgr.copy(); R = bgr.copy(); th = 2 if mod == "IR" else 3
        for o in sub[k]:
            if o["label"] != "crack": cv2.polylines(L, [np.round(o["points"]).astype(np.int32)], True, (0, 200, 0), th, cv2.LINE_AA)
        for m, s in zip(masks, scores):
            cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(R, cs, -1, (0, 255, 255) if s >= 0.3 else (255, 255, 0), th, cv2.LINE_AA)
        n_yolo = sum(o["label"] != "crack" for o in sub[k]); w = 700; h = int(bgr.shape[0] * w / bgr.shape[1]); bar = np.zeros((22, 2 * w + 6, 3), np.uint8)
        cv2.putText(bar, f"{mod} {Path(k).stem}  LEFT: YOLO panels {n_yolo}   RIGHT: SAM3 'solar panel' {len(scores)} masks (>=0.3: {(scores >= 0.3).sum()})", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        rows.append(np.vstack([bar, np.hstack([cv2.resize(L, (w, h)), np.full((h, 6, 3), 255, np.uint8), cv2.resize(R, (w, h))])]))
        print(mod, Path(k).stem, "YOLO", n_yolo, "SAM3", len(scores), ">=0.3:", int((scores >= 0.3).sum()), flush=True)
    W = max(r.shape[1] for r in rows); rows = [cv2.copyMakeBorder(r, 0, 8, 0, W - r.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rows]
    cv2.imwrite("outputs/experiments/test_ir_vis_compare/sam3_vs_yolo_test.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
