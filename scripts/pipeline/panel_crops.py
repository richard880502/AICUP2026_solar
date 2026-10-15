"""Stage-2 data: every IR panel rectified to a canonical crop (long side vertical) plus the pixel-wise median of its nearest neighbour panels.

The hotspot task is a per-panel decision (hotspot polygons replace panel polygons), so a classifier on rectified panels sees every panel at the same size
and orientation whatever the scene (train dense 29 px landscape, close-ups 154 px, false-colour test 45 px portrait).  The neighbour median keeps the
"warmer than the panels around it" information that per-panel normalisation destroyed in the earlier failed classifiers (#6/#9/#13/#15).

  train  labelled polygons (solar_panel / hotspot) of all 1046 train images; strict group, hotspot type, dense flag
  test   all polygons of a submission file (default #25) on the grey-converted test images; index into the submission for writing back

    python scripts/pipeline/panel_crops.py train
    python scripts/pipeline/panel_crops.py test --sub outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
from panel_roi import quad_of  # noqa: E402

W, H = 48, 80; K = 8; OUT = Path("data/cache/panel_cls")


def upright(q):
    """Re-order a tl,tr,br,bl quad so that its long side maps to the canvas height."""
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2; h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return q if h >= w else np.array([q[1], q[2], q[3], q[0]], np.float32)


def rectify(g, q):
    M = cv2.getPerspectiveTransform(upright(q).astype(np.float32), np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32))
    return cv2.warpPerspective(g, M, (W, H), flags=cv2.INTER_AREA if cv2.contourArea(q) > W * H else cv2.INTER_LINEAR)


def normalise(g, med=180.0, rng_=89.0):
    """Per-image robust standardisation of the grey image (non-black pixels: median -> med, p5-p95 range -> rng_).  Train originals are ~180 / 89, the converted
    false-colour test images ~203 / 155 (docs/METHOD_REPORT_v25.md); this removes that contrast gap for every crop."""
    m = g > 5
    if m.sum() < 100: return g
    lo, hi = np.percentile(g[m], [5, 95]); out = (g.astype(np.float32) - np.median(g[m])) / max(hi - lo, 1.0) * rng_ + med
    return np.where(m, np.clip(out, 6, 255), 0).astype(np.uint8)


def image_panels(g, polys):
    """crops, neighbour-median crops, quads for one image."""
    Q = [quad_of(np.asarray(p, np.float32)) for p in polys]; C = np.stack([rectify(g, q) for q in Q]) if Q else np.zeros((0, H, W), np.uint8)
    cen = np.array([q.mean(0) for q in Q]) if Q else np.zeros((0, 2)); ctx = np.empty_like(C); nctx = np.zeros(len(Q), np.int16)
    for i in range(len(Q)):
        d = np.linalg.norm(cen - cen[i], axis=1); d[i] = np.inf; nb = np.argsort(d)[:K]; nb = nb[np.isfinite(d[nb])]
        ctx[i] = np.median(C[nb], axis=0).astype(np.uint8) if len(nb) else C[i]; nctx[i] = len(nb)
    return C, ctx, np.array(Q, np.float32).reshape(-1, 8), nctx


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("split", choices=["train", "test"]); ap.add_argument("--normalise", action="store_true", help="per-image contrast standardisation before rectifying; writes <split>_n.npz"); ap.add_argument("--sub", default="outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); rows = []; crops = []; ctxs = []; quads = []; ncs = []
    if a.split == "train":
        from make_transplant import hotspot_type
        from pvdefect.datasets.labelme import load_train
        st = json.load(open("data/processed/splits_strict.json")); gid = dict(zip(st["ids"], st["group"]))
        for s in load_train("data/raw/9_16_train_set/train", "IR"):
            P = [sh for sh in s.shapes if sh.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(sh.points, np.float32)) >= 150]
            if not P: continue
            g = cv2.imread(str(s.image_path), 0); g = normalise(g) if a.normalise else g; C, X, Q, n = image_panels(g, [sh.points for sh in P]); crops.append(C); ctxs.append(X); quads.append(Q); ncs.append(n)
            for sh, q in zip(P, Q):
                rows.append({"img": s.sample_id, "group": int(gid.get(s.sample_id, -1)), "dense": len(s.shapes) >= 60, "label": int(sh.label == "hotspot"),
                             "type": hotspot_type(g, P, sh) if sh.label == "hotspot" else "normal", "size": float(np.sqrt(cv2.contourArea(q.reshape(4, 2))))})
    else:
        sub = json.load(open(a.sub)); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
        for k in sorted(x for x in sub if "/IR/" in x):
            idx = [i for i, o in enumerate(sub[k]) if len(o["points"]) >= 3 and cv2.contourArea(np.asarray(o["points"], np.float32)) >= 150]
            if not idx: continue
            g = cv2.imread(f"data/processed/test_ir_gray/{k}", 0); g = normalise(g) if a.normalise else g; C, X, Q, n = image_panels(g, [sub[k][i]["points"] for i in idx]); crops.append(C); ctxs.append(X); quads.append(Q); ncs.append(n)
            for i, q in zip(idx, Q):
                rows.append({"key": k, "obj": i, "domain": "false-colour" if k in cols else "grey", "sub_label": sub[k][i]["label"], "size": float(np.sqrt(cv2.contourArea(q.reshape(4, 2))))})
    np.savez_compressed(OUT / f"{a.split}{'_n' if a.normalise else ''}.npz", crops=np.concatenate(crops), ctx=np.concatenate(ctxs), quads=np.concatenate(quads), nctx=np.concatenate(ncs), rows=json.dumps(rows))
    print(f"{a.split}: {len(rows)} panels from {len(crops)} images" + (f", hotspots {sum(r['label'] for r in rows)}" if a.split == "train" else "") + f" -> {OUT}")


if __name__ == "__main__":
    main()
