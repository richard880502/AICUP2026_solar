"""VLM as a candidate VERIFIER for IR hotspots (no fine-tuning): YOLO proposes boxes, Qwen3-VL rates each one 1-5.

  --mode prep   build candidates + crops and write a jsonl (no VLM needed):
                  val  : held-out fold images shrunk x--scale onto a black canvas (like eval_scaled.py), YOLO A at conf --conf,
                         each candidate labelled hit=1 if IoU >= 0.5 with a GT hotspot  -> offline AUC of VLM score vs YOLO confidence
                  test : candidates of an existing official-format submission (its hotspots), no labels
  --mode score  ask the VLM (vLLM, OpenAI API) for each candidate; writes <prefix>.scored.jsonl and prints AUCs (val)

    python scripts/pipeline/vlm_verify.py --mode prep --split val --weights outputs/checkpoints/IR_f1_640_scale065/weights/best.pt
    python scripts/pipeline/vlm_verify.py --mode score --prefix outputs/experiments/vlm_verify/val_s0.5
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

from pvdefect.datasets.labelme import load_train
from pvdefect.inference.polygon import simplify
from pvdefect.inference.postprocess import polygon_nms
from pvdefect.models.vlm.client import VlmClient, image_part, text_part

PROMPT = ("你是太陽能板熱像檢測專家。這是一張熱紅外線影像（越亮越熱）。圖1是整張影像，圖2是局部放大，兩張圖中的紅框都標出同一片待判斷的面板，周圍是相鄰面板。\n"
          "請比較紅框面板與相鄰面板：紅框面板內是否有局部異常發熱（例如明顯偏亮的斑塊、亮點或不規則亮區），而相鄰面板沒有？\n"
          "評分 1 到 5：1 = 與鄰居無差異（正常），3 = 不確定，5 = 明顯有局部異常發熱。只回傳 JSON：{\"score\": 整數}")
SCHEMA = {"type": "object", "properties": {"score": {"type": "integer", "minimum": 1, "maximum": 5}}, "required": ["score"]}


def crops(img, poly, side=448):
    """(whole image with the red candidate, zoomed context crop with the red candidate), both RGB uint8."""
    H, W = img.shape[:2]; p = np.asarray(poly, np.float32); x0, y0 = p.min(0); x1, y1 = p.max(0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = max(x1 - x0, y1 - y0, 12) * 2.0
    bx0, by0, bx1, by1 = int(max(cx - r, 0)), int(max(cy - r, 0)), int(min(cx + r, W)), int(min(cy + r, H))
    zoom = img[by0:by1, bx0:bx1].copy(); k = side / max(zoom.shape[:2]); zoom = cv2.resize(zoom, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    cv2.polylines(zoom, [np.round((p - [bx0, by0]) * k).astype(np.int32)], True, (255, 0, 0), 2)
    whole = img.copy(); cv2.polylines(whole, [np.round(p).astype(np.int32)], True, (255, 0, 0), max(2, round(max(H, W) / 250)))
    s = 640 / max(H, W); whole = cv2.resize(whole, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else whole
    return whole, zoom


def prep(a):
    from ultralytics import YOLO
    from pvdefect.inference.yolo_predict import predict_chunked
    out = Path(a.prefix); out.parent.mkdir(parents=True, exist_ok=True); (out.parent / (out.name + "_img")).mkdir(exist_ok=True); rows = []
    if a.split == "val":
        sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
        val = [s for s in load_train(a.train_root, "IR") if fold_of[s.sample_id] == a.fold]; rng = np.random.default_rng(0); paths, gts = [], {}
        for s in val:
            img = cv2.imread(str(s.image_path)); H, W = img.shape[:2]; h, w = max(int(H * a.scale), 8), max(int(W * a.scale), 8); canvas = np.zeros_like(img)
            ox, oy = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1)); canvas[oy:oy + h, ox:ox + w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            p = out.parent / (out.name + "_img") / f"{s.sample_id}.png"; cv2.imwrite(str(p), canvas); paths.append(str(p))
            gts[s.sample_id] = [Polygon(sh.points * a.scale + [ox, oy]).buffer(0) for sh in s.shapes if sh.label == "hotspot"]
        model = YOLO(a.weights); names = model.names
        for s, path, r in zip(val, paths, predict_chunked(model, paths, conf=a.conf, imgsz=640, device=a.device, retina_masks=True, batch=4)):
            polys, scores = [], []
            if r.masks is not None:
                for xy, c, cf in zip(r.masks.xy, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                    if len(xy) >= 3 and names[int(c)] == "hotspot": polys.append(np.asarray(xy, np.float32)); scores.append(float(cf))
            img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            for i in (polun := polygon_nms(polys, scores, 0.5, 0.8) if polys else []):
                pg = simplify(polys[i], 0.02); P = Polygon(pg).buffer(0)
                hit = int(any(g.intersects(P) and g.intersection(P).area / max(g.union(P).area, 1e-9) >= 0.5 for g in gts[s.sample_id]))
                whole, zoom = crops(img, pg); base = out.parent / (out.name + "_img") / f"{s.sample_id}_{len(rows)}"
                cv2.imwrite(str(base) + "_w.jpg", whole[:, :, ::-1]); cv2.imwrite(str(base) + "_z.jpg", zoom[:, :, ::-1])
                rows.append({"id": f"{s.sample_id}_{len(rows)}", "conf": scores[i], "hit": hit, "whole": str(base) + "_w.jpg", "zoom": str(base) + "_z.jpg"})
    else:
        sub = json.loads(Path(a.submission).read_text(encoding="utf-8"))
        for k, objs in sub.items():
            if "/IR/" not in k: continue
            img = cv2.cvtColor(cv2.imread(str(Path(a.test_root) / k)), cv2.COLOR_BGR2RGB)
            for j, o in enumerate(objs):
                if o["label"] != "hotspot": continue
                whole, zoom = crops(img, np.array(o["points"])); base = out.parent / (out.name + "_img") / f"{Path(k).stem}_{j}"
                cv2.imwrite(str(base) + "_w.jpg", whole[:, :, ::-1]); cv2.imwrite(str(base) + "_z.jpg", zoom[:, :, ::-1])
                rows.append({"id": f"{k}#{j}", "key": k, "idx": j, "whole": str(base) + "_w.jpg", "zoom": str(base) + "_z.jpg"})
    Path(str(out) + ".jsonl").write_text("\n".join(json.dumps(r) for r in rows)); print(f"{len(rows)} candidates" + (f", {sum(r['hit'] for r in rows)} hits" if rows and "hit" in rows[0] else ""))


def score_all(a):
    from sklearn.metrics import roc_auc_score
    rows = [json.loads(l) for l in Path(a.prefix + ".jsonl").read_text().splitlines()]; client = VlmClient(base_url=a.base_url, model=a.model, timeout=600)

    def ask(r):
        parts = [text_part(PROMPT)] + [image_part(cv2.cvtColor(cv2.imread(r[k]), cv2.COLOR_BGR2RGB)) for k in ("whole", "zoom")]
        for _ in range(2):
            try: return int(client.ask_json(parts, SCHEMA, max_tokens=20, temperature=0.0)["score"])
            except Exception: pass
        return None
    with ThreadPoolExecutor(a.workers) as ex:
        for r, sc in zip(rows, ex.map(ask, rows)): r["vlm"] = sc
    Path(a.prefix + ".scored.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    ok = [r for r in rows if r["vlm"] is not None]; print(f"{len(ok)}/{len(rows)} scored; score histogram", np.bincount([r["vlm"] for r in ok], minlength=6)[1:].tolist())
    if ok and "hit" in ok[0] and 0 < sum(r["hit"] for r in ok) < len(ok):
        y = np.array([r["hit"] for r in ok]); v = np.array([r["vlm"] for r in ok], float); c = np.array([r["conf"] for r in ok])
        z = lambda x: (x - x.mean()) / (x.std() + 1e-9)
        print(f"AUC  YOLO conf {roc_auc_score(y, c):.3f} | VLM {roc_auc_score(y, v):.3f} | conf+VLM {roc_auc_score(y, z(c) + z(v)):.3f}  (hit rate {y.mean():.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prep", "score"], required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--prefix", default="outputs/experiments/vlm_verify/val_s0.5")
    ap.add_argument("--weights"), ap.add_argument("--submission")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train"), ap.add_argument("--splits", default="data/processed/splits.json")
    ap.add_argument("--test-root", default="data/processed/test_ir_gray")
    ap.add_argument("--fold", type=int, default=1), ap.add_argument("--scale", type=float, default=0.5), ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--base-url", default="http://localhost:8288/v1"), ap.add_argument("--model", default="qwen3-vl-30b-a3b-instruct-fp8"), ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(); prep(a) if a.mode == "prep" else score_all(a)


if __name__ == "__main__":
    main()
