"""Tiles for the 'Claude judges the hotspots' experiment: one tile per candidate panel = [context window with the panel outlined | rectified panel x2 | panel minus neighbour median].

Images are shown contrast-normalised (median 180 / p5-p95 range 89, same as the classifier) so that false-colour-converted and native grey images look alike.

    python scripts/analysis/vlm_tiles.py ref                 # labelled reference sheets from train
    python scripts/analysis/vlm_tiles.py quiz --n 120        # blind quiz from train panels (truth in data/cache/vlm/quiz_truth.json)
    python scripts/analysis/vlm_tiles.py pool --per 30       # montages of the test candidate pool (data/cache/vlm/montages/pool_XXX.jpg + order json)
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
from panel_crops import H, W, image_panels, normalise, rectify  # noqa: E402
from panel_roi import quad_of  # noqa: E402

OUT = Path("data/cache/vlm"); TH = 150


def tile(gn, quad, ctx_img_panels, label):
    """gn: normalised grey image; quad: 4x2; ctx_img_panels: (crop, ctx) rectified crop + neighbour median."""
    c, x = ctx_img_panels; cen = quad.mean(0); side = max(np.ptp(quad[:, 0]), np.ptp(quad[:, 1])) * 3.2 + 40; x0, y0 = int(cen[0] - side / 2), int(cen[1] - side / 2); s = int(side)
    pad = cv2.copyMakeBorder(gn, s, s, s, s, cv2.BORDER_CONSTANT, value=0); win = pad[y0 + s:y0 + s + s, x0 + s:x0 + s + s]; win = cv2.resize(win, (TH, TH), interpolation=cv2.INTER_CUBIC)
    win = cv2.cvtColor(win, cv2.COLOR_GRAY2BGR); q = ((quad - [x0, y0]) * TH / side).astype(np.int32); cv2.polylines(win, [q], True, (0, 0, 255), 1, cv2.LINE_AA)
    r = cv2.cvtColor(cv2.resize(c, (int(W * 1.9), TH), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    d = np.clip((c.astype(np.int16) - x.astype(np.int16)) * 2 + 128, 0, 255).astype(np.uint8); d = cv2.cvtColor(cv2.resize(d, (int(W * 1.9), TH), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
    t = np.hstack([win, np.full((TH, 2, 3), 255, np.uint8), r, np.full((TH, 2, 3), 255, np.uint8), d]); t = cv2.copyMakeBorder(t, 15, 3, 3, 3, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, str(label), (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160), 1, cv2.LINE_AA); return t


def montage(tiles, cols):
    h, w = tiles[0].shape[:2]; tiles = tiles + [np.full((h, w, 3), 255, np.uint8)] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def train_panels(seed=0):
    from make_transplant import hotspot_type
    from pvdefect.datasets.labelme import load_train
    st = json.load(open("data/processed/splits_strict.json")); gid = dict(zip(st["ids"], st["group"])); items = []
    for s in load_train("data/raw/9_16_train_set/train", "IR"):
        P = [sh for sh in s.shapes if sh.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(sh.points, np.float32)) >= 150]
        if not P or not any(sh.label == "hotspot" for sh in P): continue
        g = normalise(cv2.imread(str(s.image_path), 0)); C, X, Q, _ = image_panels(g, [sh.points for sh in P]); ty = [hotspot_type(cv2.imread(str(s.image_path), 0), P, sh) if sh.label == "hotspot" else "normal" for sh in P]
        items.append({"img": s.sample_id, "group": int(gid.get(s.sample_id, -1)), "g": g, "C": C, "X": X, "Q": Q.reshape(-1, 4, 2), "lab": [int(sh.label == "hotspot") for sh in P], "type": ty})
    return items


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["ref", "quiz", "pool"]); ap.add_argument("--n", type=int, default=120); ap.add_argument("--per", type=int, default=30); ap.add_argument("--cols", type=int, default=5); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--min-votes", type=int, default=0); ap.add_argument("--from-n", type=int, default=0); ap.add_argument("--prefix", default="pool"); ap.add_argument("--pool-file", default="pool.json"); a = ap.parse_args()
    (OUT / "montages").mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(a.seed)
    if a.mode in ("ref", "quiz"):
        items = train_panels(); by_group = {}
        for it in items:
            for j, l in enumerate(it["lab"]):
                if l: by_group.setdefault(it["group"], []).append((it, j))
        groups = sorted(by_group)
    if a.mode == "ref":
        sel = []
        for t in ("point", "spread", "area"):
            cand = [(it, j) for it in items for j in range(len(it["lab"])) if it["type"][j] == t]; gs = sorted({it["group"] for it, _ in cand}); rng.shuffle(gs)
            for g in gs[:6]: c = [(it, j) for it, j in cand if it["group"] == g]; sel.append(c[int(rng.integers(len(c)))] + (t,))
        tiles = [tile(it["g"], it["Q"][j], (it["C"][j], it["X"][j]), f"HOT-{t}") for it, j, t in sel]
        norm = []
        for it, j, t in sel[::2]:
            nb = [k for k in range(len(it["lab"])) if it["lab"][k] == 0]; k = nb[int(rng.integers(len(nb)))]; norm.append(tile(it["g"], it["Q"][k], (it["C"][k], it["X"][k]), "NORMAL"))
        cv2.imwrite(str(OUT / "montages" / "ref_hot.jpg"), montage(tiles, a.cols), [cv2.IMWRITE_JPEG_QUALITY, 90]); cv2.imwrite(str(OUT / "montages" / "ref_normal.jpg"), montage(norm, a.cols), [cv2.IMWRITE_JPEG_QUALITY, 90]); print("ref sheets written")
    elif a.mode == "quiz":
        picks = []; n_hot = a.n // 3
        while len(picks) < n_hot:  # hotspots: one per group round-robin
            g = groups[len(picks) % len(groups)]; it, j = by_group[g][int(rng.integers(len(by_group[g])))]; picks.append((it, j))
        for it, j in list(picks):  # hard negatives: panels of the same images
            for _ in range(2):
                nb = [k for k in range(len(it["lab"])) if it["lab"][k] == 0]; picks.append((it, nb[int(rng.integers(len(nb)))]))
        order = rng.permutation(len(picks)); truth = {}; tiles = []
        for q, o in enumerate(order):
            it, j = picks[o]; tiles.append(tile(it["g"], it["Q"][j], (it["C"][j], it["X"][j]), q)); truth[q] = {"label": it["lab"][j], "type": it["type"][j], "img": it["img"]}
        json.dump(truth, open(OUT / "quiz_truth.json", "w")); (OUT / "quiz_tiles").mkdir(exist_ok=True)
        for q, t in enumerate(tiles): cv2.imwrite(str(OUT / "quiz_tiles" / f"{q:03d}.png"), t)
        used = {v["img"] for v in truth.values()}; refs = []
        for ty in ("point", "spread", "area"):  # few-shot references from train images that are NOT in the quiz
            c = [(it, j) for it in items if it["img"] not in used for j in range(len(it["lab"])) if it["type"][j] == ty]; gs = sorted({it["group"] for it, _ in c}); rng.shuffle(gs)
            for g in gs[:2]:
                cc = [(it, j) for it, j in c if it["group"] == g]; it, j = cc[int(rng.integers(len(cc)))]; refs.append((1, ty, tile(it["g"], it["Q"][j], (it["C"][j], it["X"][j]), f"hot {ty}")))
        nn = [(it, j) for it in items if it["img"] not in used for j in range(len(it["lab"])) if it["lab"][j] == 0]
        for _ in range(6): it, j = nn[int(rng.integers(len(nn)))]; refs.append((0, "normal", tile(it["g"], it["Q"][j], (it["C"][j], it["X"][j]), "normal")))
        (OUT / "ref_tiles").mkdir(exist_ok=True)
        for i, (lab, ty, t) in enumerate(refs): cv2.imwrite(str(OUT / "ref_tiles" / f"{i:02d}_{lab}_{ty}.png"), t)
        for m in range(0, len(tiles), a.per): cv2.imwrite(str(OUT / "montages" / f"quiz_{m // a.per:02d}.jpg"), montage(tiles[m:m + a.per], a.cols), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"quiz: {len(tiles)} tiles in {(len(tiles) + a.per - 1) // a.per} montages")
    else:
        pool = json.load(open(OUT / a.pool_file)); base = json.load(open("outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json")); pool.sort(key=lambda p: (p["key"], p["obj"])); cur = None; tiles = []; order = []
        for n, p in enumerate(pool):
            if p["votes"] < a.min_votes or n < a.from_n: continue
            if p["key"] != cur:
                cur = p["key"]; g = normalise(cv2.imread(f"data/processed/test_ir_gray/{cur}", 0)); idx = [i for i, o in enumerate(base[cur]) if len(o["points"]) >= 3 and cv2.contourArea(np.asarray(o["points"], np.float32)) >= 150]
                C, X, Q, _ = image_panels(g, [base[cur][i]["points"] for i in idx])
            j = idx.index(p["obj"])
            tiles.append(tile(g, Q[j].reshape(4, 2), (C[j], X[j]), n)); order.append(p)
        json.dump(order, open(OUT / ("pool_order.json" if a.prefix == "pool" else f"{a.prefix}_order.json"), "w"))
        for m in range(0, len(tiles), a.per): cv2.imwrite(str(OUT / "montages" / f"{a.prefix}_{m // a.per:03d}.jpg"), montage(tiles[m:m + a.per], a.cols), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"pool: {len(tiles)} tiles in {(len(tiles) + a.per - 1) // a.per} montages")


if __name__ == "__main__":
    main()
