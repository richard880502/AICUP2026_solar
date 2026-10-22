"""Audits and visualizes the actual exported India MIL submission polygons.

Usage:
    python -m scripts.analysis.review_india_mil_submission

Checks complete official-format files, original object geometry, label counts
and retained/new selections. Test overlap and examples are diagnostics, not
test accuracy. No thresholds or model parameters are adjusted here.
"""

import argparse
import collections
import pathlib
import subprocess
import sys
from typing import Any

import matplotlib
import matplotlib.patches
import matplotlib.pyplot
import numpy as np
import PIL.Image

from scripts.analysis import deduplicate_hotspots
from scripts.analysis import hotspot_improvement_common
from scripts.pipeline import hotspot_mil_candidate


matplotlib.use("Agg")
ROOT = pathlib.Path("outputs/experiments/india_full_20261020")


def selected(data: dict[str, Any]) -> set[tuple[str, int]]:
    """Identifies hotspot objects without assigning test truth."""
    result = set()
    for key, objects in data.items():
        for index, item in enumerate(objects):
            if item["label"] == "hotspot":
                result.add((key, index))
    return result


def format_check(path: pathlib.Path, log_path: pathlib.Path) -> int:
    """Runs the supplied official checker and saves its complete output."""
    completed = subprocess.run(
        [
            sys.executable,
            "data/raw/9_16_train_set/make_submission.py",
            "--check",
            str(path.resolve()),
            "--test-images",
            str(pathlib.Path("data/processed/test_images.csv").resolve()),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    log_path.write_text(
        completed.stdout + completed.stderr,
        encoding="utf-8",
    )
    completed.check_returncode()
    return completed.returncode


def audit(
    path: pathlib.Path,
    baseline: dict[str, Any],
    root: pathlib.Path,
) -> dict[str, Any]:
    """Runs the official checker and validates full geometry invariants."""
    data = hotspot_improvement_common.read(path)
    hotspot_mil_candidate.audit_geometry(baseline, data)
    exit_code = format_check(path, root / (path.stem + "_format.log"))
    original = selected(baseline)
    current = selected(data)
    duplicates = 0
    labels: collections.Counter[str] = collections.Counter()
    for key, objects in data.items():
        labels.update(item["label"] for item in objects)
        if "/IR/" in key:
            groups = deduplicate_hotspots.hotspot_groups(objects, 0.9)
            duplicates += sum(len(members) - 1 for members in groups.values())
    return {
        "path": str(path.resolve()),
        "sha256": hotspot_improvement_common.digest(path),
        "official_format_exit": exit_code,
        "images": len(data),
        "labels": dict(labels),
        "retained_original": len(original & current),
        "added": len(current - original),
        "removed": len(original - current),
        "near_duplicate_hotspots_iou09": duplicates,
        "geometry_order_eo_crack_preserved": True,
        "test_ground_truth": None,
    }


def sample_keys(submissions: dict[str, Any]) -> list[str]:
    """Includes requested prior examples and largest changes by color domain."""
    baseline = submissions["Original"]
    full = submissions["Full1153"]
    colors = set(hotspot_improvement_common.read(pathlib.Path(
        "outputs/experiments/test_IR_false_colour_images.json",
    )))
    result = ["test/IR/image/test_309.jpg", "test/IR/image/test_001.jpg"]
    for colored in (True, False):
        candidates = []
        for key, objects in baseline.items():
            if "/IR/" not in key or (key in colors) != colored:
                continue
            count = 0
            for first, second in zip(objects, full[key]):
                count += first["label"] != second["label"]
            candidates.append((count, key))
        for _, key in sorted(candidates, reverse=True):
            if key not in result:
                result.append(key)
            if len(result) == (4 if colored else 6):
                break
    return result


def draw(axis: Any, pixels: np.ndarray, objects: list[Any]) -> int:
    """Draws every submitted hotspot polygon, with object counts in titles."""
    axis.imshow(pixels)
    count = 0
    for item in objects:
        if item["label"] == "hotspot":
            count += 1
            axis.add_patch(matplotlib.patches.Polygon(
                item["points"],
                closed=True,
                fill=False,
                edgecolor="lime",
                linewidth=0.9,
            ))
    axis.axis("off")
    return count


def visualize(submissions: dict[str, Any], root: pathlib.Path) -> list[str]:
    """Writes side-by-side final-file examples and one overview image."""
    keys = sample_keys(submissions)
    overview, axes = matplotlib.pyplot.subplots(
        len(keys),
        len(submissions),
        figsize=(16, 3.2 * len(keys)),
        squeeze=False,
    )
    for row, key in enumerate(keys):
        with PIL.Image.open(
            pathlib.Path("data/raw/9_30_test_set") / key,
        ) as img:
            pixels = np.array(img.convert("RGB"))
        figure, columns = matplotlib.pyplot.subplots(
            1,
            len(submissions),
            figsize=(16, 3.8),
        )
        for column, (name, data) in enumerate(submissions.items()):
            count = draw(columns[column], pixels, data[key])
            columns[column].set_title(f"{name}: n={count}")
            draw(axes[row, column], pixels, data[key])
            axes[row, column].set_title(
                f"{pathlib.Path(key).name} {name}: {count}",
            )
        figure.tight_layout()
        figure.savefig(root / (pathlib.Path(key).stem + ".png"), dpi=140)
        matplotlib.pyplot.close(figure)
    overview.tight_layout()
    overview.savefig(root / "overview.jpg", dpi=120)
    matplotlib.pyplot.close(overview)
    return keys


def main() -> None:
    """Requires all three candidates and exports a complete artifact audit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    options = parser.parse_args()
    root = options.root / "submission_review"
    root.mkdir(parents=True, exist_ok=True)
    baseline = hotspot_improvement_common.read(
        options.root / "original_geometry_best_known_text.json",
    )
    submissions = {"Original": baseline}
    reports = {}
    paths = {
        "Control192": "final_official_mil_india_control192_rgb_20261020.json",
        "Full1153": "final_official_mil_india_full_annotated_rgb_20261020.json",
        "Original+MIL": (
            "final_official_original_plus_mil_india_full_rgb_20261020.json"
        ),
    }
    for name, filename in paths.items():
        path = pathlib.Path("outputs/submissions/candidates") / filename
        reports[name] = audit(path, baseline, root)
        submissions[name] = hotspot_improvement_common.read(path)
    keys = visualize(submissions, root)
    hotspot_improvement_common.write(root / "audit.json", {
        "complete": True,
        "candidates": reports,
        "sample_images": keys,
        "overview": str((root / "overview.jpg").resolve()),
        "scope": "official format and invariants; no official new score",
    })
    print(reports, flush=True)


if __name__ == "__main__":
    main()
