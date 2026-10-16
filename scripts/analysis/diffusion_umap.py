"""Where do the diffusion-painted panels sit relative to REAL train normals / train hotspots / test grey / test false-colour?  (DINOv3 features of the rectified 64x96 panel, UMAP, 10-NN vote.)

Generated panels are re-found from data/cache/diffusion_probe/gen/<sample>_<hot|normal>.png: the changed pixels vs the (normalised) original identify the painted panel polygon.  Real references come from
outputs/experiments/panel_space/cache.npz (panel_feature_space.py).  Outputs: outputs/experiments/diffusion_probe/{umap.png, samples.jpg, report.txt}   (local only: competition-derived crops)
    python scripts/analysis/diffusion_umap.py --device cuda:0
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, ".")
from panel_crops import normalise  # noqa: E402
from panel_feature_space import canon, dino_embed  # noqa: E402
from panel_roi import quad_of  # noqa: E402
from pvdefect.datasets.labelme import load_train  # noqa: E402

GEN = Path("data/cache/diffusion_probe/gen"); OUT = Path("outputs/experiments/diffusion_probe")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    train = {s.sample_id: s for s in load_train("data/raw/9_16_train_set/train", "IR")}; crops, meta, windows = [], [], []
    for f in sorted(glob.glob(str(GEN / "*.png"))):
        stem = Path(f).stem; sid, kind = stem.rsplit("_", 1); s = train[sid]; g = normalise(cv2.imread(str(s.image_path), 0)); gen = cv2.imread(f, 0)
        diff = cv2.GaussianBlur((np.abs(gen.astype(int) - g.astype(int)) > 3).astype(np.float32), (0, 0), 1.0) > 0.2
        best = None
        for sh in s.shapes:
            if sh.label not in ("solar_panel", "hotspot"): continue
            m = np.zeros(g.shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(sh.points)).astype(np.int32)], 1); ov = int((diff & (m > 0)).sum())
            if best is None or ov > best[0]: best = (ov, np.asarray(sh.points, np.float32))
        if best is None or best[0] < 20: continue
        q = quad_of(best[1]); crops.append(canon(gen, q)); meta.append({"kind": kind, "sid": sid})
        c = q.mean(0).astype(int); x0, y0 = max(c[0] - 70, 0), max(c[1] - 70, 0); w0 = g[y0:y0 + 140, x0:x0 + 140]; w1 = gen[y0:y0 + 140, x0:x0 + 140]
        w0 = cv2.copyMakeBorder(w0, 0, 140 - w0.shape[0], 0, 140 - w0.shape[1], cv2.BORDER_CONSTANT); w1 = cv2.copyMakeBorder(w1, 0, 140 - w1.shape[0], 0, 140 - w1.shape[1], cv2.BORDER_CONSTANT)
        qq = (q - [x0, y0]).astype(np.int32); a_ = cv2.cvtColor(w0, cv2.COLOR_GRAY2BGR); b_ = cv2.cvtColor(w1, cv2.COLOR_GRAY2BGR); cv2.polylines(a_, [qq], True, (0, 0, 255), 1); cv2.polylines(b_, [qq], True, (0, 0, 255), 1)
        t = np.hstack([cv2.resize(a_, (210, 210)), cv2.resize(b_, (210, 210))]); t = cv2.copyMakeBorder(t, 16, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)); cv2.putText(t, f"{kind}: original | painted", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 160), 1); windows.append(t)
    print(f"generated panels recovered: {len(crops)} ({sum(m['kind'] == 'hot' for m in meta)} hot, {sum(m['kind'] == 'normal' for m in meta)} normal-decoy)")
    if not crops: return
    pick = [i for i, m in enumerate(meta) if m["kind"] == "hot"][:6] + [i for i, m in enumerate(meta) if m["kind"] == "normal"][:4]
    cv2.imwrite(str(OUT / "samples.jpg"), np.vstack([np.hstack(windows[i:i + 2]) for i in pick[::2] if i + 1 < len(windows)] if len(pick) > 1 else windows[:1]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    z = np.load("outputs/experiments/panel_space/cache.npz", allow_pickle=True); rows = json.loads(str(z["rows"])); E = z["dino"]; dom = np.array([r["domain"] for r in rows]); lab = np.array([r["label"] for r in rows])
    rng = np.random.default_rng(0); grp = np.array(["train normal"] * len(rows), dtype=object)
    grp[(dom == "train") & (lab != "normal")] = "train hotspot"; grp[dom == "test grey"] = "test grey"; grp[dom == "test false-colour"] = "test false-colour"
    keep = np.concatenate([rng.choice(np.where(grp == "train normal")[0], 2500, replace=False), np.where(grp == "train hotspot")[0], rng.choice(np.where(grp == "test grey")[0], 2500, replace=False), rng.choice(np.where(grp == "test false-colour")[0], 2500, replace=False)])
    Eg = dino_embed(np.stack(crops), a.device); X = np.concatenate([E[keep], Eg]); g2 = np.concatenate([grp[keep], np.array([f"generated {m['kind']}" for m in meta], dtype=object)])
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=10, metric="cosine").fit(E[keep]); _, j = nn.kneighbors(Eg); votes = grp[keep][j]; rep = []
    for kind in ("hot", "normal"):
        v = votes[[i for i, m in enumerate(meta) if m["kind"] == kind]]; rep.append(f"10-NN vote of generated '{kind}' panels (n={len(v)}): " + " | ".join(f"{k} {np.mean(v == k):.0%}" for k in ("train normal", "train hotspot", "test grey", "test false-colour")))
    import umap
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    Z = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0, metric="cosine").fit_transform(X); sty = {"train normal": ("#9db4ea", 3, 0.35, "o"), "train hotspot": ("red", 14, 0.9, "o"), "test grey": ("#2ca02c", 3, 0.35, "o"), "test false-colour": ("#ff7f0e", 3, 0.35, "o"), "generated hot": ("black", 70, 1.0, "*"), "generated normal": ("magenta", 50, 1.0, "X")}
    fig, ax = plt.subplots(1, 2, figsize=(18, 8))
    for k, (c, s, al, mk) in sty.items(): m = g2 == k; ax[0].scatter(Z[m, 0], Z[m, 1], s=s, alpha=al, color=c, marker=mk, label=f"{k} ({m.sum()})")
    ax[0].legend(markerscale=2); ax[0].set_title("DINOv3 panel features: real vs diffusion-painted"); sel = np.isin(g2, ["train hotspot", "generated hot", "generated normal", "train normal"])
    for k in ("train normal", "train hotspot", "generated hot", "generated normal"): c, s, al, mk = sty[k]; m = g2 == k; ax[1].scatter(Z[m, 0], Z[m, 1], s=s, alpha=al if k != "train normal" else 0.15, color=c, marker=mk)
    xs, ys = Z[sel, 0], Z[sel, 1]; ax[1].set_xlim(xs.min() - 1, xs.max() + 1); ax[1].set_ylim(ys.min() - 1, ys.max() + 1); ax[1].set_title("zoom: train hotspots (red) vs generated hot (black) / decoy (magenta)")
    for a_ in ax: a_.set_xticks([]); a_.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT / "umap.png", dpi=105); (OUT / "report.txt").write_text("\n".join(rep) + "\n"); print("\n".join(rep))


if __name__ == "__main__":
    main()
