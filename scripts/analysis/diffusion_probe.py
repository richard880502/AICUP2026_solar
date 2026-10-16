"""Zero-shot probe: can Stable Diffusion 1.5 inpainting paint labelled hotspots that are statistically indistinguishable from real ones?

Normal dense TRAIN scenes (no hotspot).  For each: mask = polygon of one random normal panel; paint a hotspot (label hotspot) with prompt A, and on ANOTHER random normal panel paint a plain normal panel with prompt B (decoy, label normal).
Only the pixels inside the (feathered) mask are pasted back, so the background keeps the original noise (a full-image VAE round trip is a known generator fingerprint).
Quality checks (all label-free on test; reference = REAL train panels):
  rule score    top-40 mean of the high-passed residual of the painted panel vs real hotspots vs real normals
  noise         std of (crop - gaussian(crop, 1.5)) inside the panel vs real panels
  fingerprint   logistic-regression AUC  generated vs real (hotspot vs hotspot, normal-decoy vs real normal), grouped CV by image; 0.5 = indistinguishable
Outputs data/cache/diffusion_probe/{gen,montage.jpg}.   python scripts/analysis/diffusion_probe.py --n 40 --device cuda:0
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "."); sys.path.insert(0, "scripts/analysis")
from panel_crops import image_panels, normalise  # noqa: E402
from panel_roi import quad_of  # noqa: E402
from pvdefect.datasets.labelme import load_train  # noqa: E402

OUT = Path("data/cache/diffusion_probe"); PROMPT_HOT = "infrared thermal camera image of a solar panel array, one solar panel has a distinct bright hot spot, grayscale thermal image"
PROMPT_NORMAL = "infrared thermal camera image of a solar panel array, a normal solar panel with uniform temperature and no hot spot, grayscale thermal image"; NEG = "color, text, watermark, blur, drawing"


def rule(c, x):
    r = c.astype(np.float32) - x.astype(np.float32); hp = r - cv2.GaussianBlur(r, (0, 0), 10); return float(np.sort(hp[6:-6, 5:-5].ravel())[-40:].mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--steps", type=int, default=30); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    from diffusers import StableDiffusionInpaintPipeline
    pipe = StableDiffusionInpaintPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting", cache_dir="/tmp2/richard/hf_cache/hub", torch_dtype=torch.float16, variant="fp16", safety_checker=None, local_files_only=True).to(a.device)
    rng = np.random.default_rng(a.seed); (OUT / "gen").mkdir(parents=True, exist_ok=True)
    items = [s for s in load_train("data/raw/9_16_train_set/train", "IR") if len(s.shapes) >= 30 and all(sh.label != "hotspot" for sh in s.shapes)]; rng.shuffle(items); rec = []
    for s in items[:a.n]:
        g0 = cv2.imread(str(s.image_path), 0); g = normalise(g0); H0, W0 = g.shape; pans = [sh for sh in s.shapes if sh.label == "solar_panel" and cv2.contourArea(np.asarray(sh.points, np.float32)) > 300]
        if len(pans) < 6: continue
        pick = rng.choice(len(pans), 2, replace=False); polys_all = [np.asarray(sh.points, np.float32) for sh in s.shapes if sh.label in ("solar_panel", "hotspot")]
        for kind, pi, prompt in (("hot", pick[0], PROMPT_HOT), ("normal", pick[1], PROMPT_NORMAL)):
            poly = np.asarray(pans[pi].points, np.float32); m = np.zeros((H0, W0), np.uint8); cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 255)
            img = Image.fromarray(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)); msk = Image.fromarray(cv2.dilate(m, np.ones((3, 3), np.uint8)))
            W8, H8 = (W0 // 8) * 8, (H0 // 8) * 8
            res = pipe(prompt=prompt, negative_prompt=NEG, image=img.resize((W8, H8)), mask_image=msk.resize((W8, H8)), num_inference_steps=a.steps, guidance_scale=7.5, height=H8, width=W8, generator=torch.Generator(a.device).manual_seed(int(rng.integers(1 << 30)))).images[0]
            gen = cv2.cvtColor(np.array(res.resize((W0, H0))), cv2.COLOR_RGB2GRAY); alpha = cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), 1.2)[..., None] if False else cv2.GaussianBlur((m > 0).astype(np.float32), (0, 0), 1.2)
            out = np.clip(g.astype(np.float32) * (1 - alpha) + gen.astype(np.float32) * alpha, 0, 255).astype(np.uint8); name = f"{s.sample_id}_{kind}"; cv2.imwrite(str(OUT / "gen" / f"{name}.png"), out)
            C, X, Q, _ = image_panels(out, polys_all); idx = [i for i, p in enumerate(polys_all) if np.allclose(p, poly)][0]; rec.append({"img": s.sample_id, "kind": kind, "name": name, "crop": C[idx], "ctx": X[idx], "rule": rule(C[idx], X[idx])})
        print(len(rec), flush=True)
    z = np.load("data/cache/panel_cls/train_n.npz", allow_pickle=True); rows = json.loads(str(z["rows"])); lab = np.array([r["label"] for r in rows]); C = z["crops"]; X = z["ctx"]
    real_hot = np.where(lab == 1)[0]; real_nor = rng.choice(np.where(lab == 0)[0], 1500, replace=False)
    rh = np.array([rule(C[i], X[i]) for i in real_hot]); rn = np.array([rule(C[i], X[i]) for i in real_nor]); gh = np.array([r["rule"] for r in rec if r["kind"] == "hot"]); gn = np.array([r["rule"] for r in rec if r["kind"] == "normal"])
    q = lambda v: np.percentile(v, [10, 50, 90]).round(1).tolist(); print(f"rule top-40 score p10/50/90 | real hotspots {q(rh)} | generated 'hot' {q(gh)} | real normals {q(rn)} | generated 'normal' decoys {q(gn)}")
    noise = lambda c: float((c.astype(np.float32) - cv2.GaussianBlur(c.astype(np.float32), (0, 0), 1.5))[6:-6, 5:-5].std())
    print(f"high-frequency noise std (median) | real normals {np.median([noise(C[i]) for i in real_nor]):.2f} | generated {np.median([noise(r['crop']) for r in rec]):.2f}")
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    def small(cr, cx): r = cr.astype(np.float32) - cx.astype(np.float32); return np.concatenate([cv2.resize(r[6:-6, 5:-5], (12, 20), interpolation=cv2.INTER_AREA).ravel(), cv2.resize(cr[6:-6, 5:-5].astype(np.float32), (12, 20), interpolation=cv2.INTER_AREA).ravel(), [noise(cr)]])
    for kind, realidx in (("normal", real_nor), ("hot", real_hot)):
        gs = [r for r in rec if r["kind"] == kind]; Xg = np.stack([small(r["crop"], r["ctx"]) for r in gs]); Xr = np.stack([small(C[i], X[i]) for i in realidx[:max(len(gs) * 3, 60)]])
        Xa = np.concatenate([Xg, Xr]); y = np.r_[np.ones(len(Xg)), np.zeros(len(Xr))]; grp = np.r_[[r["img"] for r in gs], [f"real{i}" for i in range(len(Xr))]]
        p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.05)), Xa, y, cv=GroupKFold(5), groups=grp, method="predict_proba")[:, 1]; print(f"fingerprint AUC generated-{kind} vs real-{kind}: {roc_auc_score(y, p):.3f} (n_gen={len(Xg)}, n_real={len(Xr)})")
    tiles = []
    for r in rec[:16]:
        c = cv2.resize(r["crop"], (48 * 2, 80 * 2), interpolation=cv2.INTER_NEAREST); d = np.clip((r["crop"].astype(int) - r["ctx"].astype(int)) * 2 + 128, 0, 255).astype(np.uint8); d = cv2.resize(d, (96, 160), interpolation=cv2.INTER_NEAREST)
        t = cv2.cvtColor(np.hstack([c, d]), cv2.COLOR_GRAY2BGR); t = cv2.copyMakeBorder(t, 14, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)); cv2.putText(t, f"{r['kind']} {r['rule']:.0f}", (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 160), 1); tiles.append(t)
    ref = [cv2.copyMakeBorder(cv2.cvtColor(np.hstack([cv2.resize(C[i], (96, 160), interpolation=cv2.INTER_NEAREST), cv2.resize(np.clip((C[i].astype(int) - X[i].astype(int)) * 2 + 128, 0, 255).astype(np.uint8), (96, 160), interpolation=cv2.INTER_NEAREST)]), cv2.COLOR_GRAY2BGR), 14, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in real_hot[::max(len(real_hot) // 8, 1)][:8]]
    for t in ref: cv2.putText(t, "REAL hot", (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (160, 0, 0), 1)
    rows_ = [np.hstack(tiles[i:i + 8]) for i in range(0, 16, 8)] + [np.hstack(ref)]; cv2.imwrite(str(OUT / "montage.jpg"), np.vstack(rows_)); print("saved", OUT / "montage.jpg")


if __name__ == "__main__":
    main()
