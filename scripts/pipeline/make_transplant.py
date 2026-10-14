"""Panel-transplant augmentation: break the "this array position / this site = hotspot" memorisation.

Evidence (strict groups): the 234 dense training scenes (>=60 panels) come from only 8 groups; the 181 with a hotspot from 5. The same physical
panel is the hotspot in dozens of frames, and 96% of hotspot images have exactly ONE hotspot. A detector can memorise the position instead of
learning what a hotspot panel looks like; on new test scenes it then picks the wrong panel.

  insert  take a dense scene WITHOUT a hotspot, replace one random normal panel by a hotspot panel from another scene (label -> hotspot)
  remove  take a dense scene WITH a hotspot, replace that panel by a normal panel from another scene (label -> solar_panel)
The source panel is perspective-warped onto the target quad (aspect ratios must match within 30%); its median grey level is shifted to the
target's median so only the RELATIVE internal pattern is transplanted (no "whole panel is brighter" shortcut). Only TRAIN-fold images are used.
The output is a YOLO-seg dataset = the plain train images of the fold split (symlinks) + the synthetic images.

    python scripts/pipeline/make_transplant.py --fold 1 --n-insert 400 --n-remove 200
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from pvdefect.datasets.labelme import load_train
from panel_roi import quad_of


def aspect(q):
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2; h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return w / max(h, 1e-3)


def region_median(gray, q):
    m = np.zeros(gray.shape, np.uint8); cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1); v = gray[m.astype(bool)]
    return (float(np.median(v)) if v.size else 0.0), m.astype(bool)


def transplant(tgt_gray, tgt_q, src_gray, src_q, gain=1.0, shift=0.0):
    M = cv2.getPerspectiveTransform(src_q.astype(np.float32), tgt_q.astype(np.float32))
    warped = cv2.warpPerspective(src_gray, M, (tgt_gray.shape[1], tgt_gray.shape[0]), flags=cv2.INTER_LINEAR)
    med_t, mask = region_median(tgt_gray, tgt_q); med_s, _ = region_median(src_gray, src_q)
    out = tgt_gray.copy(); out[mask] = np.clip((warped[mask] - med_s) * gain + med_t + shift, 0, 255); return out


def panel_median(gray, quad, min_pixels=200):
    """Median grey level inside a panel quad, or None when there are too few usable (non-black) pixels."""
    med, mask = region_median(gray, quad); v = gray[mask]; v = v[v > 5]
    return float(np.median(v)) if v.size >= min_pixels else None


def area_shift(gray, hot_quad, normal_quads, k=8, min_neighbours=3, max_delta=40.0):
    """Brightness the source hotspot has ABOVE its own normal neighbours (robust median of the k nearest normal panels of the same image),
    clipped to [0, max_delta].  None = neighbours not reliable (caller falls back to the plain median alignment and counts it).
    Negative offsets (colder-than-neighbours anomalies) are deliberately not reproduced: the competition label definition is not known."""
    hot = panel_median(gray, hot_quad)
    if hot is None: return None
    c = hot_quad.mean(0); near = sorted(normal_quads, key=lambda q: float(np.linalg.norm(q.mean(0) - c)))[:k]
    meds = [m for m in (panel_median(gray, q) for q in near) if m is not None]
    if len(meds) < min_neighbours: return None
    base = float(np.median(meds)); return float(np.clip(hot - base, 0.0, max_delta))


def hotspot_type(gray, sheets_panels, hot_shape):
    """point / spread / area for one hotspot panel (rough proxy): area = panel median above the image's other panels (z > 0.5);
    spread = otherwise but >= 20% of the panel is clearly brighter than its own median (strip, many hot cells, large patch); point = the rest."""
    def pix(sh):
        m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.round(np.asarray(sh.points)).astype(np.int32)], 1); return gray[m.astype(bool)].astype(np.float32)
    meds = np.array([np.median(pix(x)) for x in sheets_panels]); med = np.median(meds); sp = max(1.4826 * np.median(np.abs(meds - med)), 1.0)
    v = pix(hot_shape); z = (np.median(v) - med) / sp; rng_ = max(np.percentile(gray[gray > 5], 95) - np.percentile(gray[gray > 5], 5), 1)
    if z > 0.5: return "area"
    return "spread" if (v > np.median(v) + 0.25 * rng_).mean() >= 0.2 else "point"


def procedural_hotspot(gray, quad, rng, mix=(0.5, 0.3, 0.2)):
    """Draw a NEW synthetic hotspot on a normal panel (appearances the training set does not contain; no source panel needed).
    blob  = soft round / elliptical bright spot with a faint speckled halo (the test_075 type);
    block = 1-3 sharp-edged rectangles on a 6x10 cell grid (substring / cell-block patches);
    strip = vertical strip of the panel, sometimes only its lower part.
    The pattern is drawn on a panel-shaped canvas (additive grey levels), perspective-warped onto the quad and added inside the quad only.
    Returns (image, kind, peak added grey level)."""
    Wc = 160; Hc = max(int(round(Wc / max(aspect(quad), 0.2))), 40); kind = ("blob", "block", "strip")[int(rng.choice(3, p=np.asarray(mix, float) / np.sum(mix)))]
    yy, xx = np.mgrid[0:Hc, 0:Wc].astype(np.float32); pat = np.zeros((Hc, Wc), np.float32)
    if kind == "blob":
        cx, cy = rng.uniform(0.15, 0.85) * Wc, rng.uniform(0.12, 0.88) * Hc; rx = rng.uniform(0.03, 0.12) * Wc; ry = rx * rng.uniform(0.6, 1.6); th = rng.uniform(0, np.pi)
        dx, dy = xx - cx, yy - cy; d2 = ((dx * np.cos(th) + dy * np.sin(th)) / rx) ** 2 + ((-dx * np.sin(th) + dy * np.cos(th)) / ry) ** 2; peak = rng.uniform(40, 140)
        halo = np.exp(-d2 / (2 * 2.5 ** 2)); pat = peak * np.exp(-d2 ** 1.5) + 0.18 * peak * halo + halo * cv2.GaussianBlur(rng.normal(0, 14, (Hc, Wc)).astype(np.float32), (0, 0), 1.0)
    elif kind == "block":
        peak = rng.uniform(15, 55)
        for _ in range(1 + int(rng.random() < 0.3) + int(rng.random() < 0.1)):
            kw, kh = int(rng.integers(1, 4)), int(rng.integers(1, 5)); c0, r0 = int(rng.integers(0, 6 - kw + 1)), int(rng.integers(0, 10 - kh + 1))
            pat[int(r0 * Hc / 10):int((r0 + kh) * Hc / 10), int(c0 * Wc / 6):int((c0 + kw) * Wc / 6)] = peak * rng.uniform(0.7, 1.0)
        pat = cv2.GaussianBlur(pat, (0, 0), 1.2)
    else:
        peak = rng.uniform(15, 45); w = rng.uniform(0.2, 0.5); x0 = rng.uniform(0, 1 - w); y0 = rng.uniform(0.0, 0.4) if rng.random() < 0.3 else 0.0
        pat[int(y0 * Hc):, int(x0 * Wc):int((x0 + w) * Wc)] = peak; pat = cv2.GaussianBlur(pat, (0, 0), 1.0)
    M = cv2.getPerspectiveTransform(np.array([[0, 0], [Wc - 1, 0], [Wc - 1, Hc - 1], [0, Hc - 1]], np.float32), quad.astype(np.float32))
    warped = cv2.warpPerspective(pat, M, (gray.shape[1], gray.shape[0]), flags=cv2.INTER_LINEAR); mask = region_median(gray, quad)[1]
    out = gray.copy(); out[mask] = np.clip(gray[mask].astype(np.float32) + warped[mask], 0, 255); return out, kind, float(warped[mask].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train"), ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--fold", type=int, default=1), ap.add_argument("--n-insert", type=int, default=400), ap.add_argument("--n-remove", type=int, default=200)
    ap.add_argument("--decoys", type=int, default=0, help="extra NORMAL-over-NORMAL transplants per synthetic image (label unchanged) so that resampling artefacts carry no label information")
    ap.add_argument("--jpeg", type=int, default=0, help="re-encode synthetic images as JPEG with this quality (0 = PNG)")
    ap.add_argument("--suffix", default="", help="dataset folder suffix")
    ap.add_argument("--balanced", action="store_true", help="balanced hotspot sources: bucket = scene group (all dense-scene hotspots are ONE physical panel -> one bucket); draw type by --mix, then bucket uniformly, then a source inside it")
    ap.add_argument("--mix", type=float, nargs=3, default=[0.5, 0.2, 0.3], help="target share of hotspot source types: point (local bright dots), spread (strip / many hot cells / large patch), area (whole panel warmer than neighbours)")
    ap.add_argument("--gain-jitter", type=float, default=0.0, help="random gain on the transplanted relative pattern (1 +- this), so a rare source is never pasted identically")
    ap.add_argument("--area-preserve", action="store_true", help="v23: for AREA-type source hotspots keep their brightness advantage over the source image's normal neighbours instead of aligning to the target panel median (point/spread, remove and decoys unchanged)")
    ap.add_argument("--area-max-delta", type=float, default=40.0, help="upper bound (grey levels) of the preserved area shift")
    ap.add_argument("--area-gain-jitter", type=float, default=0.0, help="relative jitter (+-) of the area shift only")
    ap.add_argument("--n-procedural", type=int, default=0, help="v7: EXTRA insert images (after the transplant loop, own RNG -> the other synthetic images are unchanged) whose hotspot is drawn procedurally (soft blob / cell block / strip) instead of pasted")
    ap.add_argument("--proc-mix", type=float, nargs=3, default=[0.5, 0.3, 0.2], help="share of procedural kinds: blob block strip")
    ap.add_argument("--splits-strict", default="data/processed/splits_strict.json")
    ap.add_argument("--all-train", action="store_true", help="train on ALL labelled images (val = the --fold images, also in train; local val is not informative anyway)")
    ap.add_argument("--min-panels", type=int, default=30), ap.add_argument("--seed", type=int, default=0), ap.add_argument("--out-root", default="data/processed/yolo")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed)
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    allit = load_train(a.train_root, "IR"); va = [s for s in allit if fold_of[s.sample_id] == a.fold]
    tr = allit if a.all_train else [s for s in allit if fold_of[s.sample_id] != a.fold]
    out = Path(a.out_root).resolve() / f"IR_fold{a.fold}_transplant{a.suffix}"; cid = {"solar_panel": 0, "hotspot": 1}
    for sub in ("images/train", "images/val", "labels/train", "labels/val"): (out / sub).mkdir(parents=True, exist_ok=True)

    def write_labels(path, shapes, W, Hh):
        path.write_text("\n".join(f"{cid[s['label']]} " + " ".join(f"{v:.6f}" for v in np.clip(np.asarray(s['points']) / [W, Hh], 0, 1).ravel()) for s in shapes) + "\n")
    for split, items in (("train", tr), ("val", va)):  # the plain fold split (same as IR_fold1)
        for s in items:
            link = out / "images" / split / s.image_path.name
            if link.is_symlink() or link.exists(): link.unlink()
            os.symlink(s.image_path.resolve(), link)
            write_labels(out / "labels" / split / f"{s.sample_id}.txt", [{"label": sh.label, "points": sh.points} for sh in s.shapes], s.width, s.height)
    dense = [s for s in tr if len(s.shapes) >= a.min_panels]; with_h = [s for s in dense if any(sh.label == "hotspot" for sh in s.shapes)]; no_h = [s for s in dense if all(sh.label != "hotspot" for sh in s.shapes)]
    hot_src = [(s, quad_of(sh.points)) for s in tr for sh in s.shapes if sh.label == "hotspot"]
    nor_src = [(s, quad_of(sh.points)) for s in dense for sh in s.shapes if sh.label == "solar_panel"]
    print(f"train {len(tr)} | dense {len(dense)} (with hotspot {len(with_h)}, without {len(no_h)}) | hotspot sources {len(hot_src)} | normal sources {len(nor_src)}")
    pick_hot = lambda: hot_src[int(rng.integers(len(hot_src)))]
    if a.balanced:
        gid = dict(zip(json.loads(Path(a.splits_strict).read_text())["ids"], json.loads(Path(a.splits_strict).read_text())["group"])); pools = {}; tcount = {}
        for (S_, q_) in hot_src:
            g_ = cv2.imread(str(S_.image_path), 0); pans = [x for x in S_.shapes if x.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(x.points, np.float32)) >= 150]
            sh_ = min((x for x in S_.shapes if x.label == "hotspot"), key=lambda x: np.linalg.norm(quad_of(x.points).mean(0) - q_.mean(0)))
            ty = hotspot_type(g_, pans, sh_); bucket = "dense" if len(S_.shapes) >= 60 else f"g{gid.get(S_.sample_id, S_.sample_id)}"
            pools.setdefault(ty, {}).setdefault(bucket, []).append((S_, q_)); tcount[ty] = tcount.get(ty, 0) + 1
        print("hotspot source types (panels):", tcount, "| buckets per type:", {t: len(b) for t, b in pools.items()})
        types = [t for t in ("point", "spread", "area") if t in pools]; mix = dict(zip(("point", "spread", "area"), a.mix)); pr = np.array([mix[t] for t in types], float); pr /= pr.sum()
        def pick_hot():
            t = types[int(rng.choice(len(types), p=pr))]; b = list(pools[t]); pool = pools[t][b[int(rng.integers(len(b)))]]; return pool[int(rng.integers(len(pool)))]
    cache = {}
    def gray(s):
        if s.sample_id not in cache:
            if len(cache) > 60: cache.clear()
            cache[s.sample_id] = cv2.imread(str(s.image_path), 0)
        return cache[s.sample_id]
    stats = {"area": [], "point": 0, "spread": 0, "fallback": 0, "sat": []}; src_info = {}
    def source_info(Sx, sq):
        """(type, area shift or None) for one hotspot source; cached.  Only called with --area-preserve."""
        key = (Sx.sample_id, tuple(np.round(sq.ravel(), 1)))
        if key not in src_info:
            g = gray(Sx); pans = [x for x in Sx.shapes if x.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(x.points, np.float32)) >= 150]
            shp = min((x for x in Sx.shapes if x.label == "hotspot"), key=lambda x: np.linalg.norm(quad_of(x.points).mean(0) - sq.mean(0)))
            ty = hotspot_type(g, pans, shp); sh = None
            if ty == "area": sh = area_shift(g, sq, [quad_of(x.points) for x in Sx.shapes if x.label == "solar_panel" and cv2.contourArea(np.asarray(x.points, np.float32)) >= 150], max_delta=a.area_max_delta)
            src_info[key] = (ty, sh)
        return src_info[key]
    n_ok = {"insert": 0, "remove": 0}
    for kind, n, targets in (("insert", a.n_insert, no_h), ("remove", a.n_remove, with_h)):
        k = 0
        while n_ok[kind] < n and k < n * 20:
            k += 1; T = targets[int(rng.integers(len(targets)))]; tg = gray(T)
            if kind == "insert":
                cands = [sh for sh in T.shapes if sh.label == "solar_panel" and cv2.contourArea(np.asarray(sh.points, np.float32)) > 150]
                if not cands: continue
                P = cands[int(rng.integers(len(cands)))]; Sx, sq = pick_hot()
            else:
                P = [sh for sh in T.shapes if sh.label == "hotspot"][0]; Sx, sq = nor_src[int(rng.integers(len(nor_src)))]
            if Sx.sample_id == T.sample_id: continue
            tq = quad_of(P.points)
            if abs(np.log(aspect(sq) / aspect(tq))) > 0.3: continue
            shift = 0.0
            if a.area_preserve and kind == "insert":
                ty, sh = source_info(Sx, sq)
                if ty != "area": stats[ty] += 1
                else:
                    if sh is None: stats["fallback"] += 1
                    else:
                        shift = sh * (1.0 + (float(rng.uniform(-a.area_gain_jitter, a.area_gain_jitter)) if a.area_gain_jitter else 0.0)); stats["area"].append(shift)
            img = transplant(tg, tq, gray(Sx), sq, 1.0 + (float(rng.uniform(-a.gain_jitter, a.gain_jitter)) if a.gain_jitter else 0.0), shift); name = f"tp_{kind}_{n_ok[kind]:04d}"
            if a.area_preserve and kind == "insert" and shift > 0:
                m_ = region_median(tg, tq)[1]; stats["sat"].append(float((img[m_] >= 250).mean()))
            others = [sh for sh in T.shapes if sh.label == "solar_panel" and sh is not P and cv2.contourArea(np.asarray(sh.points, np.float32)) > 150]
            for _ in range(min(a.decoys, len(others))):  # decoys: a random normal panel replaced by another aspect-matched normal panel
                D = others[int(rng.integers(len(others)))]; dq = quad_of(D.points)
                for _try in range(20):
                    Sd, sdq = nor_src[int(rng.integers(len(nor_src)))]
                    if Sd.sample_id != T.sample_id and abs(np.log(aspect(sdq) / aspect(dq))) <= 0.3: img = transplant(img, dq, gray(Sd), sdq); break
            ext = "jpg" if a.jpeg else "png"
            cv2.imwrite(str(out / "images" / "train" / f"{name}.{ext}"), img, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg] if a.jpeg else [])
            shapes = [{"label": ("hotspot" if (kind == "insert" and sh is P) else "solar_panel" if (kind == "remove" and sh is P) else sh.label), "points": sh.points} for sh in T.shapes]
            write_labels(out / "labels" / "train" / f"{name}.txt", shapes, T.width, T.height); n_ok[kind] += 1
    if a.n_procedural:
        prng = np.random.default_rng(a.seed + 7919); n_p = 0; k = 0; kinds = {}; peaks = []
        while n_p < a.n_procedural and k < a.n_procedural * 20:
            k += 1; T = no_h[int(prng.integers(len(no_h)))]; tg = gray(T); cands = [sh for sh in T.shapes if sh.label == "solar_panel" and cv2.contourArea(np.asarray(sh.points, np.float32)) > 150]
            if not cands: continue
            P = cands[int(prng.integers(len(cands)))]; img, kd, pk = procedural_hotspot(tg, quad_of(P.points), prng, a.proc_mix); kinds[kd] = kinds.get(kd, 0) + 1; peaks.append(pk); name = f"tp_proc_{n_p:04d}"
            others = [sh for sh in T.shapes if sh.label == "solar_panel" and sh is not P and cv2.contourArea(np.asarray(sh.points, np.float32)) > 150]
            for _ in range(min(a.decoys, len(others))):
                D = others[int(prng.integers(len(others)))]; dq = quad_of(D.points)
                for _try in range(20):
                    Sd, sdq = nor_src[int(prng.integers(len(nor_src)))]
                    if Sd.sample_id != T.sample_id and abs(np.log(aspect(sdq) / aspect(dq))) <= 0.3: img = transplant(img, dq, gray(Sd), sdq); break
            ext = "jpg" if a.jpeg else "png"; cv2.imwrite(str(out / "images" / "train" / f"{name}.{ext}"), img, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg] if a.jpeg else [])
            write_labels(out / "labels" / "train" / f"{name}.txt", [{"label": ("hotspot" if sh is P else sh.label), "points": sh.points} for sh in T.shapes], T.width, T.height); n_p += 1
        print(f"procedural: {n_p} images, kinds {kinds}, peak added grey level p10/50/90 = {np.percentile(peaks, [10, 50, 90]).round(1).tolist()}")
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n  1: hotspot\n")
    print(f"synthetic: insert {n_ok['insert']}, remove {n_ok['remove']} -> {out}/data.yaml")
    if a.area_preserve:
        ar = np.array(stats["area"]); print(f"area-preserve: inserts of type point {stats['point']}, spread {stats['spread']}, area {len(ar) + stats['fallback']} (shifted {len(ar)}, fallback to v22 alignment {stats['fallback']})")
        if len(ar): print(f"  area shift (grey levels) p10/50/90/max = {np.percentile(ar, [10, 50, 90]).round(1).tolist()} / {ar.max():.1f}; shifted pastes with >= 250 saturation share: mean {np.mean(stats['sat']):.3f}, max {np.max(stats['sat']):.3f}")


if __name__ == "__main__":
    main()
