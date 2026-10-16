"""UMAP of AnyThermal panel features (same crops as the probe): train normal / train hotspots by type / test grey / test false-colour, with the #29 hotspots highlighted; next to it the same
plot for DINOv3 features of the same panels, so the two backbones can be compared.  Output: outputs/experiments/anythermal/umap.png (+ report.txt with 10-NN domain votes).
    python scripts/analysis/anythermal_umap.py --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
from anythermal_probe import embed  # noqa: E402
from panel_feature_space import dino_embed  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--n", type=int, default=3000); a = ap.parse_args(); out = Path("outputs/experiments/anythermal"); out.mkdir(parents=True, exist_ok=True)
    zt = np.load("data/cache/panel_cls/train_n.npz", allow_pickle=True); rt = json.loads(str(zt["rows"])); ze = np.load("data/cache/panel_cls/test_n.npz", allow_pickle=True); re_ = json.loads(str(ze["rows"]))
    rng = np.random.default_rng(0); y = np.array([r["label"] for r in rt]); typ = np.array([r["type"] for r in rt]); dom = np.array([r["domain"] for r in re_])
    s29 = json.load(open("outputs/submissions/uploaded/final_official_claude_judged_s2.json")); h29 = np.array([s29[r["key"]][r["obj"]]["label"] == "hotspot" for r in re_])
    ti = np.concatenate([np.where(y == 1)[0], rng.choice(np.where(y == 0)[0], a.n, replace=False)])
    ei = np.unique(np.concatenate([rng.choice(np.where(dom == "grey")[0], a.n, replace=False), rng.choice(np.where(dom == "false-colour")[0], a.n, replace=False), np.where(h29)[0]]))
    lab = np.array([("train " + typ[i]) if y[i] else "train normal" for i in ti] + [("#29 hotspot (" + dom[i] + ")") if h29[i] else ("test " + dom[i]) for i in ei], dtype=object)
    crops = np.concatenate([zt["crops"][ti], ze["crops"][ei]])
    import umap
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from sklearn.neighbors import NearestNeighbors
    sty = [("train normal", "#9db4ea", 3, 0.3), ("test grey", "#2ca02c", 3, 0.3), ("test false-colour", "#ff7f0e", 3, 0.3), ("train point", "red", 12, 0.9), ("train spread", "darkred", 12, 0.9), ("train area", "purple", 12, 0.9),
           ("#29 hotspot (grey)", "black", 16, 0.9), ("#29 hotspot (false-colour)", "gold", 10, 0.9)]
    fig, ax = plt.subplots(1, 2, figsize=(20, 9)); rep = []
    for j, (name, E) in enumerate((("AnyThermal", embed(crops, a.device)), ("DINOv3", dino_embed(crops, a.device)))):
        Z = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0, metric="cosine").fit_transform(E)
        for k, c, s, al in sty:
            m = lab == k; ax[j].scatter(Z[m, 0], Z[m, 1], s=s, alpha=al, color=c, label=f"{k} ({m.sum()})", edgecolors="none")
        ax[j].set_title(f"{name} panel features"); ax[j].set_xticks([]); ax[j].set_yticks([]); ax[j].legend(markerscale=2, fontsize=8)
        tr = np.where(np.char.startswith(lab.astype(str), "train"))[0]; nn = NearestNeighbors(n_neighbors=10, metric="cosine").fit(E[tr]); is_hot = np.array([not l.endswith("normal") for l in lab[tr]])
        for k in ("test grey", "test false-colour", "#29 hotspot (grey)", "#29 hotspot (false-colour)"):
            q = np.where(lab == k)[0]; d, jj = nn.kneighbors(E[q]); rep.append(f"{name}: {k:28s} n={len(q):4d} | median cosine distance to nearest train panel {np.median(d[:, 0]):.3f} | share of train-hotspot neighbours {is_hot[jj].mean():.1%}")
    fig.tight_layout(); fig.savefig(out / "umap.png", dpi=100); (out / "report.txt").write_text("\n".join(rep) + "\n"); print("\n".join(rep))


if __name__ == "__main__":
    main()
