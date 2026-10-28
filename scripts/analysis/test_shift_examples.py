"""Which test IR images differ most from the training set?  Representative examples of the train/test shift.

For every IR image (train: 1046 raw grey; test: 696 grey-converted, i.e. the input the A model sees) a DINOv3-B image embedding
(mean patch token, L2-normalised) is computed.  A test image's "support" = cosine similarity to its most similar TRAIN image.
The lowest-support test images are the ones least like anything in training.  Near-duplicate test frames are collapsed greedily
(an image is skipped if it is > 0.97 similar to one already picked) so the examples cover different scenes.

Output (local only, contains competition images -> gitignored):
  outputs/experiments/domain/test_shift_examples.jpg    rows: [test as given (false colour or grey) | grey input to the model | nearest train image]
  outputs/experiments/domain/test_shift_support.json    per-image support, subset (false colour / grey), A-model hotspot count

    python scripts/analysis/test_shift_examples.py --device 0
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "scripts/analysis")
from domain_shift import embed  # noqa: E402

sys.path.insert(0, "scripts/pipeline")
from dino_seg import Dino  # noqa: E402

OUT = Path("outputs/experiments/domain")


def label(img, text):
    img = img.copy(); cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA); return img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="0"); ap.add_argument("--n", type=int, default=8); a = ap.parse_args()
    dev = f"cuda:{a.device}"; cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    tr = sorted(Path("data/raw/9_16_train_set/train/IR/image").glob("*.jpg")); te = sorted(Path("data/processed/test_ir_gray/test/IR/image").glob("*.jpg"))
    enc = Dino("/tmp2/richard/models/dinov3/dinov3-vitb16-pretrain-lvd1689m", dev)
    with torch.no_grad(): Etr = embed([str(p) for p in tr], dev, enc); Ete = embed([str(p) for p in te], dev, enc)
    Etr /= np.linalg.norm(Etr, axis=1, keepdims=True); Ete /= np.linalg.norm(Ete, axis=1, keepdims=True)
    S = Ete @ Etr.T; nn = S.argmax(1); sup = S.max(1)
    trtr = Etr @ Etr.T; np.fill_diagonal(trtr, -1); tr_sup = trtr.max(1)  # train-to-train reference (optimistic: near-duplicate frames)
    best = json.load(open("outputs/submissions/uploaded/final_official_A_gray_c0.1.json"))
    keys = [f"test/IR/image/{p.name}" for p in te]; nh = [sum(o["label"] == "hotspot" for o in best.get(k, [])) for k in keys]
    isc = np.array([k in cols for k in keys])
    print(f"train→最近其他 train 的相似度中位數 {np.median(tr_sup):.3f}（同場景連拍，偏高）")
    print(f"test→最近 train 的相似度：全部中位數 {np.median(sup):.3f}；偽彩色還原 {np.median(sup[isc]):.3f}；原生灰階 {np.median(sup[~isc]):.3f}")
    low = sup <= np.percentile(sup, 10); print(f"最不像訓練的 10%（{low.sum()} 張）中偽彩色還原佔 {isc[low].mean():.0%}（全體 {isc.mean():.0%}）")
    print(f"#19 平均每張 hotspot：最不像的 10% {np.mean(np.array(nh)[low]):.2f}，其餘 {np.mean(np.array(nh)[~low]):.2f}")
    order = np.argsort(sup); picked = []
    for i in order:
        if all(Ete[i] @ Ete[j] < 0.97 for j in picked): picked.append(i)
        if len(picked) == a.n: break
    rows = []
    for i in picked:
        raw = cv2.imread(f"data/raw/9_30_test_set/{keys[i]}"); grey = cv2.imread(str(te[i])); trn = cv2.imread(str(tr[nn[i]]))
        sub = "偽彩色" if isc[i] else "灰階"
        rows.append(np.hstack([label(cv2.resize(raw, (320, 256)), f"{te[i].stem} {'false-colour' if isc[i] else 'grey'} sim {sup[i]:.3f} hs {nh[i]}"),
                               label(cv2.resize(grey, (320, 256)), "model input (grey)"), label(cv2.resize(trn, (320, 256)), f"nearest train {tr[nn[i]].stem}")]))
        print(f"  {te[i].stem}: {sub}，與最近訓練圖相似度 {sup[i]:.3f}（{tr[nn[i]].stem}），#19 hotspot {nh[i]} 個")
    OUT.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(OUT / "test_shift_examples.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    json.dump([{"key": k, "false_colour": bool(c), "support": float(s), "nearest_train": tr[n].name, "hotspots_v19": h} for k, c, s, n, h in zip(keys, isc, sup, nn, nh)],
              open(OUT / "test_shift_support.json", "w"), indent=0)


if __name__ == "__main__":
    main()
