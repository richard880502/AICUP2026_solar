"""Adds non-duplicate hotspot polygons from one submission to another.

This keeps every object in the base submission unchanged and supplements it
with hotspot detections from a second submission when no base hotspot on the
same image reaches the configured polygon IoU.  For example::

    python -m scripts.pipeline.union_hotspot_submissions \
        --base outputs/submissions/uploaded/base.json \
        --addition outputs/submissions/candidates/addition.json \
        --out outputs/predictions/hotspot_union.json
"""

import argparse
import json
import pathlib

from pvdefect.inference import submission_merge


def _load(path: pathlib.Path) -> submission_merge.Submission:
    """Loads a submission JSON file."""
    with path.open(encoding="utf-8") as file_handle:
        data: submission_merge.Submission = json.load(file_handle)
    return data


def _parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, type=pathlib.Path)
    parser.add_argument("--addition", required=True, type=pathlib.Path)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    parser.add_argument("--iou-threshold", default=0.5, type=float)
    parser.add_argument(
        "--mode",
        choices=("add", "replace"),
        default="add",
    )
    return parser.parse_args()


def main() -> None:
    """Builds the hotspot-union submission."""
    args = _parse_args()
    base = _load(args.base)
    addition = _load(args.addition)
    if args.mode == "replace":
        merged, added_count = submission_merge.replace_hotspots(
            base,
            addition,
        )
    else:
        merged, added_count = submission_merge.union_hotspots(
            base,
            addition,
            args.iou_threshold,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as file_handle:
        json.dump(merged, file_handle, ensure_ascii=False, indent=2)
        file_handle.write("\n")
    print(
        f"Wrote {args.out}: {args.mode} produced {added_count} hotspots."
    )


if __name__ == "__main__":
    main()
