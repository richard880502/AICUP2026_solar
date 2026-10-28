"""Train a YOLO-seg baseline on one modality / CV fold (plan Phase 1).

    python scripts/pipeline/train_yolo.py --modality IR --fold 1 --device 1 --imgsz 640

Run scripts/pipeline/to_yolo.py first. Weights default to weights/yolo11s-seg.pt (downloaded by Ultralytics).
"""
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=["EO", "IR"])
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--weights", default="weights/yolo11s-seg.pt", help="pretrained checkpoint; pretrained files live in weights/ (yolo11s.pt = detection variant)")
    ap.add_argument("--imgsz", type=int, default=None, help="default: 1024 for EO, 640 for IR")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=4, help="kept low: the box is shared")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset", default=None, help="folder under data/processed/yolo (default: <modality>_fold<fold>)")
    ap.add_argument("--scale", type=float, default=0.5, help="Ultralytics random-scale range (0.65 -> factors 0.35..1.65); test IR panels are ~2x smaller than train")
    ap.add_argument("--cache", default="ram", choices=["ram", "disk", "false"], help="decode+resize every image once (ram: ~3 GB for IR 2092 imgs). Skips JPEG decoding only; mosaic/affine/mask generation still run each epoch, so expect ~10-25%% (untested)")
    ap.add_argument("--translate", type=float, default=0.1, help="Ultralytics random translation (fraction of image); crack/hotspot positions are strongly biased in train, larger breaks that shortcut")
    ap.add_argument("--copy-paste", type=float, default=0.0, help="Ultralytics copy-paste probability (segmentation: pastes instances onto other images)")
    ap.add_argument("--close-mosaic", type=int, default=10, help="Ultralytics: last N epochs without mosaic (0 = mosaic until the end)")
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--flipud", type=float, default=0.0, help="vertical flip probability; train hotspots in dense scenes are all in the bottom row, flipping breaks that position shortcut")
    ap.add_argument("--lr0", type=float, default=None, help="initial learning rate (None = Ultralytics default); low values for fine-tuning a pretrained detector")
    ap.add_argument("--freeze", type=int, default=None, help="freeze the first N layers (backbone) when fine-tuning")
    ap.add_argument("--optimizer", default="auto")
    ap.add_argument("--save-period", type=int, default=-1, help="save a checkpoint every N epochs (1 = every epoch; the hotspot count differs a lot between snapshots)")
    ap.add_argument("--resume", default=None, help="path to last.pt; continues that run (batch/device/workers may change)")
    a = ap.parse_args()

    if a.resume:
        YOLO(a.resume).train(resume=True, workers=a.workers, batch=a.batch, device=a.device)
        return

    imgsz = a.imgsz or (1024 if a.modality == "EO" else 640)
    name = a.name or f"yolo_{a.modality}_f{a.fold}_{Path(a.weights).stem}_{imgsz}"
    data = Path(f"data/processed/yolo/{a.dataset or f'{a.modality}_fold{a.fold}'}/data.yaml").resolve()
    model = YOLO(a.weights)
    model.train(
        data=str(data), imgsz=imgsz, epochs=a.epochs, batch=a.batch, device=a.device,
        workers=a.workers, project=str(Path("outputs/checkpoints").resolve()), name=name,
        seed=a.seed, exist_ok=False, cache=(False if a.cache == "false" else a.cache), patience=30, plots=True, save_period=a.save_period, optimizer=a.optimizer, **({"lr0": a.lr0} if a.lr0 is not None else {}), **({"freeze": a.freeze} if a.freeze is not None else {}),
        # panels are viewed from many angles but never mirrored/vertical-flipped meaningfully; keep geometry mild
        flipud=a.flipud, fliplr=0.5, degrees=5.0, mosaic=1.0, scale=a.scale, translate=a.translate, copy_paste=a.copy_paste, close_mosaic=a.close_mosaic, mixup=a.mixup,
    )


if __name__ == "__main__":
    main()
