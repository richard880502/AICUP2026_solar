"""Scene-grouped 5-fold cross-validation for the EO crack/panel YOLO.

Usage:
    python -m scripts.analysis.eo_crack_cv prepare --output DATA
    python -m scripts.analysis.eo_crack_cv train --data DATA --output RUNS \
        --fold K [--imgsz 960] [--weights weights/yolo11s-seg.pt]
    python -m scripts.analysis.eo_crack_cv evaluate --data DATA --runs RUNS

The historical EO_fold1 split shares 36 of its 37 scene groups with its
training split, so its near-perfect validation hides test errors. Here all
1046 labelled EO images are split by the same scene-group folds as the
all-official IR cross-fit, each model predicts only its held fold, and the
pooled out-of-fold predictions are scored with the official TIoU formula
after the exact submission post-processing (confidence 0.5, polygon NMS,
simplify 0.02).
"""

import argparse
import json
import pathlib
from typing import Any

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

FOLDS = 5
RAW = pathlib.Path("data/raw/9_16_train_set/train/EO/image")
LABELS = pathlib.Path("data/processed/yolo/EO_fold1/labels")
PROTOCOL = pathlib.Path(
    "data/processed/yolo/crossfit_all_20261024/protocol.json",
)
NAMES = {0: "solar_panel", 1: "crack"}


def read(path: pathlib.Path) -> Any:
    """Reads one UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


def predict_one(model: Any, path: str, **options: Any) -> Any:
    """First ultralytics result for one image path."""
    return list(model.predict(path, **options))[0]


def label_path(image_id: str) -> pathlib.Path:
    """Finds the YOLO polygon label of one image in either old split."""
    for split in ("train", "val"):
        path = LABELS / split / f"{image_id}.txt"
        if path.exists():
            return path
    raise FileNotFoundError(image_id)


def prepare(output: pathlib.Path) -> None:
    """Writes one YOLO dataset per held fold using symlinks."""
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    fold_of = read(PROTOCOL)["fold_of"]
    for fold in range(FOLDS):
        root = output / f"fold{fold}"
        for split in ("train", "val"):
            (root / "images" / split).mkdir(parents=True)
            (root / "labels" / split).mkdir(parents=True)
        for image_id, held in fold_of.items():
            split = "val" if held == fold else "train"
            (root / "images" / split / f"{image_id}.jpg").symlink_to(
                (RAW / f"{image_id}.jpg").resolve())
            (root / "labels" / split / f"{image_id}.txt").symlink_to(
                label_path(image_id).resolve())
        (root / "data.yaml").write_text(
            f"path: {root.resolve()}\ntrain: images/train\nval: images/val\n"
            "names:\n  0: solar_panel\n  1: crack\n",
            encoding="utf-8",
        )
    print(json.dumps({"folds": FOLDS, "images": len(fold_of)}))


def train(options: argparse.Namespace) -> None:
    """Trains one fold with the submitted crack model's hyper-parameters."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel
    YOLO(options.weights).train(
        data=str(options.data / f"fold{options.fold}/data.yaml"),
        project=str(options.output.resolve()), name=f"fold{options.fold}",
        imgsz=options.imgsz, epochs=options.epochs, batch=options.batch,
        optimizer="AdamW", lr0=0.001667, degrees=5.0, translate=0.1,
        scale=0.5, fliplr=0.5, flipud=0.0, mosaic=1.0, close_mosaic=10,
        seed=options.seed, deterministic=True, patience=30, device=0,
        workers=4,
        plots=False, exist_ok=False,
    )


def to_polygon(points: Any) -> Polygon:
    """Valid shapely polygon from a point list."""
    shape = Polygon(points)
    return shape if shape.is_valid else shape.buffer(0)


def tiou_sums(gts: list[Any], preds: list[Any]) -> tuple[float, float]:
    """Official per-image recall and precision score sums for one class."""
    gt_shapes = [to_polygon(g) for g in gts]
    pred_shapes = [to_polygon(p) for p in preds]
    recall = 0.0
    for gt in gt_shapes:
        inter = [(gt.intersection(p).area, i)
                 for i, p in enumerate(pred_shapes)]
        inter = [x for x in inter if x[0] > 0]
        if inter:
            area, index = max(inter)
            recall += (area / gt.union(pred_shapes[index]).area
                       * area / gt.area)
    best: dict[int, float] = {}
    for pred in pred_shapes:
        inter = [(pred.intersection(g).area, j)
                 for j, g in enumerate(gt_shapes)]
        inter = [x for x in inter if x[0] > 0]
        if not inter:
            continue
        area, index = max(inter)
        others = [g for m, g in enumerate(gt_shapes)
                  if m != index and g.intersects(pred)]
        outside = 0.0
        if others:
            outside = pred.intersection(unary_union(others)).difference(
                gt_shapes[index]).area / pred.area
        score = area / gt_shapes[index].union(pred).area * (1 - outside)
        best[index] = max(best.get(index, 0.0), score)
    return recall, sum(best.values())


def nms_contours(result: Any, names: dict[int, str],
                 thresholds: dict[str, float]) -> dict[str, list[np.ndarray]]:
    """Raw mask contours kept by the submitted cut and polygon NMS."""
    # pylint: disable=import-outside-toplevel
    from pvdefect.inference.postprocess import polygon_nms
    candidates: dict[str, tuple[list[Any], list[float]]] = {}
    if result.masks is not None:
        for xy, cls, conf in zip(result.masks.xy,
                                 result.boxes.cls.cpu().numpy(),
                                 result.boxes.conf.cpu().numpy()):
            label = names[int(cls)]
            if len(xy) >= 3 and conf >= thresholds.get(label, 1.1):
                polys, scores = candidates.setdefault(label, ([], []))
                polys.append(np.asarray(xy, np.float32))
                scores.append(float(conf))
    return {
        label: [polys[i] for i in polygon_nms(polys, scores, 0.5, 0.8)]
        for label, (polys, scores) in candidates.items()
    }


def submission_shapes(result: Any, names: dict[int, str],
                      thresholds: dict[str, float]) -> dict[str, list[Any]]:
    """Applies the submitted confidence cut, polygon NMS and simplify."""
    # pylint: disable=import-outside-toplevel
    from pvdefect.inference.polygon import simplify
    output: dict[str, list[Any]] = {"solar_panel": [], "crack": []}
    for label, polys in nms_contours(result, names, thresholds).items():
        output[label].extend(simplify(p, 0.02).tolist() for p in polys)
    return output


def ground_truth(image_id: str, size: tuple[int, int]) -> dict[str, list]:
    """Pixel polygons of one image's YOLO label."""
    width, height = size
    output: dict[str, list[Any]] = {"solar_panel": [], "crack": []}
    for line in label_path(image_id).read_text(encoding="utf-8").split("\n"):
        values = line.split()
        if len(values) >= 7:
            points = (np.array(values[1:], float).reshape(-1, 2)
                      * [width, height])
            output[NAMES[int(values[0])]].append(points.tolist())
    return output


def accumulate(sums: dict[float, dict[str, list[Any]]], result: Any,
               names: dict[int, str], truth: dict[str, list]) -> None:
    """Adds one image's official score sums for every crack cut."""
    for cut, classes in sums.items():
        shapes = submission_shapes(result, names,
                                   {"solar_panel": 0.5, "crack": cut})
        for label, entry in classes.items():
            recall, precision = tiou_sums(truth[label], shapes[label])
            entry[0] += recall
            entry[1] += precision
            entry[2] += len(truth[label])
            entry[3] += len(shapes[label])


def summarize(sums: dict[float, dict[str, list[Any]]]) -> dict[str, Any]:
    """Pooled official F1, recall and precision per cut and class."""
    report: dict[str, Any] = {}
    for cut, classes in sums.items():
        report[str(cut)] = {}
        for label, (recall, precision, n_gt, n_pred) in classes.items():
            r_c = recall / n_gt if n_gt else 0.0
            p_c = precision / n_pred if n_pred else 0.0
            f1 = 2 * r_c * p_c / (r_c + p_c) if r_c + p_c else 0.0
            report[str(cut)][label] = {
                "f1": round(f1, 4), "recall": round(r_c, 4),
                "precision": round(p_c, 4), "gt": n_gt, "pred": n_pred,
            }
    return report


def evaluate(options: argparse.Namespace) -> None:
    """Pools out-of-fold predictions over several crack thresholds."""
    from ultralytics import YOLO  # pylint: disable=import-outside-toplevel
    fold_of = read(PROTOCOL)["fold_of"]
    sums: dict[float, dict[str, list[Any]]] = {
        cut: {"crack": [0.0, 0.0, 0, 0], "solar_panel": [0.0, 0.0, 0, 0]}
        for cut in options.cuts
    }
    for fold in options.folds:
        model = YOLO(str(
            options.runs / f"fold{fold}/weights/{options.checkpoint}"))
        for image_id in sorted(i for i, h in fold_of.items() if h == fold):
            result = predict_one(model, str(RAW / f"{image_id}.jpg"),
                                 imgsz=options.imgsz, conf=0.01,
                                 retina_masks=True, verbose=False,
                                 augment=options.tta, device=options.device)
            height, width = result.orig_shape
            accumulate(sums, result, model.names,
                       ground_truth(image_id, (width, height)))
    report = summarize(sums)
    name = f"oof_{options.checkpoint}_tta{int(options.tta)}{options.tag}.json"
    (options.runs / name).write_text(json.dumps(report, indent=1),
                                     encoding="utf-8")
    print(json.dumps(report, indent=1))


def main() -> None:
    """Dispatches prepare / train / evaluate."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--output", type=pathlib.Path, required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--data", type=pathlib.Path, required=True)
    fit.add_argument("--output", type=pathlib.Path, required=True)
    fit.add_argument("--fold", type=int, required=True)
    fit.add_argument("--imgsz", type=int, default=960)
    fit.add_argument("--epochs", type=int, default=30)
    fit.add_argument("--batch", type=int, default=4)
    fit.add_argument("--weights", default="weights/yolo11s-seg.pt")
    fit.add_argument("--seed", type=int, default=0)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--data", type=pathlib.Path, required=True)
    ev.add_argument("--runs", type=pathlib.Path, required=True)
    ev.add_argument("--imgsz", type=int, default=960)
    ev.add_argument("--checkpoint", default="last.pt")
    ev.add_argument("--tta", action="store_true")
    ev.add_argument("--cuts", type=float, nargs="+",
                    default=[0.25, 0.35, 0.5, 0.65])
    ev.add_argument("--device", default="0")
    ev.add_argument("--tag", default="")
    ev.add_argument("--folds", type=int, nargs="+", default=list(range(FOLDS)))
    options = parser.parse_args()
    if options.command == "prepare":
        prepare(options.output)
    elif options.command == "train":
        train(options)
    else:
        evaluate(options)


if __name__ == "__main__":
    main()
