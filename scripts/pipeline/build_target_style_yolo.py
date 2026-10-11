"""Builds an IR training set with real test-domain intensity statistics.

The defect geometry and pixel ordering come from labelled training images.
Each generated twin receives the non-background intensity histogram of one
deterministically selected, unlabeled test IR image.  This preserves masks and
thermal ranks while exposing the detector to the target camera's contrast,
quantisation, and false-colour inversion statistics.  Example::

    python -m scripts.pipeline.build_target_style_yolo \
        --source data/processed/yolo_targetmix/IR_all_colour \
        --target-images data/processed/test_ir_gray/test/IR/image \
        --out data/processed/yolo_target_style/IR_all_target_style
"""

# OpenCV exposes extension members dynamically, so pylint cannot inspect them.
# pylint: disable=no-member

import argparse
import pathlib
import zlib

import cv2

from pvdefect.preprocessing import target_style


def _replace_symlink(source: pathlib.Path, destination: pathlib.Path) -> None:
    """Creates or replaces one symlink with an absolute source target."""
    if destination.is_symlink() or destination.exists():
        destination.unlink()
    destination.symlink_to(source.resolve())


def _training_images(source: pathlib.Path) -> list[pathlib.Path]:
    """Lists only original grayscale images from the mixed source dataset."""
    image_dir = source / "images" / "train"
    return sorted(
        path
        for path in image_dir.glob("*.jpg")
        if not path.stem.endswith("_inferno")
    )


def _build_train(
    source: pathlib.Path,
    target_images: list[pathlib.Path],
    output: pathlib.Path,
) -> int:
    """Writes original and target-style training pairs."""
    image_output = output / "images" / "train"
    label_output = output / "labels" / "train"
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)

    count = 0
    for source_path in _training_images(source):
        label_path = source / "labels" / "train" / (
            f"{source_path.stem}.txt"
        )
        target_index = zlib.crc32(source_path.stem.encode("utf-8")) % len(
            target_images,
        )
        target_path = target_images[target_index]
        _write_training_pair(
            source_path,
            target_path,
            label_path,
            image_output,
            label_output,
        )
        count += 2
    return count


def _write_training_pair(
    source_path: pathlib.Path,
    target_path: pathlib.Path,
    label_path: pathlib.Path,
    image_output: pathlib.Path,
    label_output: pathlib.Path,
) -> None:
    """Writes one original and one target-styled training example."""
    source_image = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
    target_image = cv2.imread(str(target_path), cv2.IMREAD_GRAYSCALE)
    if source_image is None:
        raise ValueError(f"Cannot read source image {source_path!s}.")
    if target_image is None:
        raise ValueError(f"Cannot read target image {target_path!s}.")

    _replace_symlink(source_path, image_output / source_path.name)
    _replace_symlink(label_path, label_output / label_path.name)
    styled_stem = f"{source_path.stem}_targetstyle"
    styled_path = image_output / f"{styled_stem}.jpg"
    transferred = target_style.transfer_histogram(
        source_image,
        target_image,
    )
    if not cv2.imwrite(
        str(styled_path),
        transferred,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    ):
        raise ValueError(f"Cannot write styled image {styled_path!s}.")
    _replace_symlink(
        label_path,
        label_output / f"{styled_stem}.txt",
    )


def _build_validation(source: pathlib.Path, output: pathlib.Path) -> int:
    """Links the source validation images and labels unchanged."""
    image_output = output / "images" / "val"
    label_output = output / "labels" / "val"
    image_output.mkdir(parents=True, exist_ok=True)
    label_output.mkdir(parents=True, exist_ok=True)
    count = 0
    for source_path in sorted((source / "images" / "val").glob("*.jpg")):
        label_path = source / "labels" / "val" / f"{source_path.stem}.txt"
        _replace_symlink(source_path, image_output / source_path.name)
        _replace_symlink(label_path, label_output / label_path.name)
        count += 1
    return count


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--target-images", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    return parser.parse_args()


def main() -> None:
    """Builds the target-style YOLO dataset."""
    args = _parse_args()
    target_images = sorted(args.target_images.glob("*.jpg"))
    if not target_images:
        raise ValueError(
            f"No target JPEG images found in {args.target_images!s}."
        )
    train_count = _build_train(args.source, target_images, args.out)
    validation_count = _build_validation(args.source, args.out)
    data_yaml = target_style.ir_yolo_data_yaml(args.out)
    (args.out / "data.yaml").write_text(data_yaml, encoding="utf-8")
    print(
        f"Built {args.out}: {train_count} train and "
        f"{validation_count} validation images."
    )


if __name__ == "__main__":
    main()
