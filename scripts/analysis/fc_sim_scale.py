"""Quick check: does SCALE (smaller panels, high altitude) and/or a 90-degree rotation move simulated held-out panels into the false-colour test cluster?

Variants built from held-out fold-1 train images: an n x n mosaic of different images each shrunk to 1/n (panels 1/n the size, full frame like the test
scenes), optional rot90, then the false-colour round trip of fc_sim_stress (0.5 % stretch, INFERNO, JPEG 95, inverse LUT).  For each variant: DINOv3 10-NN
domain vote against the panel_feature_space cache, and the hand features of the panels (area, median, peak, image range).

    python scripts/analysis/fc_sim_scale.py --device 1
"""
import argparse
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, ".")
from fc_sim_stress import simulate  # noqa: E402
from panel_feature_space import canon, dino_embed  # noqa: E402
from panel_roi import quad_of  # noqa: E402
from pvdefect.datasets.labelme import load_train  # noqa: E402


def build(val, n, rot, rng, n_frames):
    """Yield (grey frame after the round trip, list of panel quads in frame coordinates)."""
    for _ in range(n_frames):
        pick = [val[i] for i in rng.choice(len(val), n * n, replace=False)]; H, W = 512, 640; h, w = H // n, W // n; frame = np.zeros((H, W), np.uint8); quads = []
        for t, s in enumerate(pick):
            g = cv2.imread(str(s.image_path), 0); sy, sx = h / g.shape[0], w / g.shape[1]; oy, ox = (t // n) * h, (t % n) * w
            frame[oy:oy + h, ox:ox + w] = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA)
            for sh in s.shapes:
                if sh.label in ("solar_panel", "hotspot"):
                    q = quad_of(np.asarray(sh.points) * [sx, sy] + [ox, oy])
                    if cv2.contourArea(q) >= 60: quads.append(q)
        if rot:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE); quads = [quad_of(np.stack([H - 1 - q[:, 1], q[:, 0]], 1)) for q in quads]
        yield simulate(frame, 0.5, 95), quads


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="1"); ap.add_argument("--frames", type=int, default=120); a = ap.parse_args()
    sp = json.load(open("data/processed/splits.json")); fo = dict(zip(sp["ids"], sp["fold"])); val = [s for s in load_train("data/raw/9_16_train_set/train", "IR") if fo[s.sample_id] == 1]
    from sklearn.neighbors import NearestNeighbors
    cache = np.load("outputs/experiments/panel_space/cache.npz", allow_pickle=True); rows = json.loads(str(cache["rows"])); E = cache["dino"]; dom = np.array([r["domain"] for r in rows]); img = np.array([r["img"] for r in rows])
    keep = ~np.isin(img, [s.sample_id for s in val]); nn = NearestNeighbors(n_neighbors=10, metric="cosine").fit(E[keep]); dref = dom[keep]; hf = cache["hand"]
    for d in ("train", "test false-colour"):
        s = dom == d; print(f"reference {d:18s}: log area {np.median(hf[s, 0]):.2f} | panel median {np.median(hf[s, 2]):.0f} | peak {np.median(hf[s, 4]):.0f} | image range {np.median(hf[s, 7]):.0f}")
    for n, rot in ((1, False), (1, True), (2, False), (2, True), (3, True)):
        rng = np.random.default_rng(0); crops, st = [], []
        for g, quads in build(val, n, rot, rng, a.frames if n > 1 else a.frames * 2):
            nz = g[g > 5]; rngi = float(np.percentile(nz, 95) - np.percentile(nz, 5)) if nz.size else 0
            for q in quads:
                c = canon(g, q); inner = c[8:-8, 8:-8].astype(np.float32); crops.append(c); st.append((np.log(max(cv2.contourArea(q), 1)), np.median(inner), np.percentile(inner, 99.5) - np.median(inner), rngi))
        crops = np.stack(crops); st = np.array(st); sel = np.random.default_rng(1).choice(len(crops), min(2500, len(crops)), replace=False)
        _, j = nn.kneighbors(dino_embed(crops[sel], f"cuda:{a.device}")); v = dref[j]
        print(f"mosaic {n}x{n} rot90 {str(rot):5s}: log area {np.median(st[:, 0]):.2f} | panel median {np.median(st[:, 1]):.0f} | peak {np.median(st[:, 2]):.0f} | image range {np.median(st[:, 3]):.0f} || 10-NN vote train {np.mean(v == 'train'):.0%} / test grey {np.mean(v == 'test grey'):.0%} / test false-colour {np.mean(v == 'test false-colour'):.0%}", flush=True)


if __name__ == "__main__":
    main()
