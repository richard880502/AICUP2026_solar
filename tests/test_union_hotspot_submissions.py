"""Tests hotspot addition and replacement between submission files."""

import pytest

from pvdefect.inference import submission_merge


_SQUARE = [[0, 0], [10, 0], [10, 10], [0, 10]]
_FAR_SQUARE = [[20, 0], [30, 0], [30, 10], [20, 10]]


def _item(label: str, points: list[list[int]]) -> dict[str, object]:
    return {"label": label, "points": points}


def test_union_adds_only_non_duplicate_hotspots() -> None:
    """Keeps the base and adds only spatially new hotspots."""
    base = {
        "image": [
            _item("solar_panel", _SQUARE),
            _item("hotspot", _SQUARE),
        ],
    }
    addition = {
        "image": [
            _item("hotspot", _SQUARE),
            _item("hotspot", _FAR_SQUARE),
        ],
    }

    merged, added_count = submission_merge.union_hotspots(
        base,
        addition,
        0.5,
    )

    assert added_count == 1
    assert len(merged["image"]) == 3
    assert len(base["image"]) == 2


def test_replace_preserves_non_hotspot_objects() -> None:
    """Changes only hotspots and does not mutate either input."""
    base = {
        "image": [
            _item("solar_panel", _SQUARE),
            _item("crack", _SQUARE),
            _item("hotspot", _SQUARE),
        ],
    }
    replacement = {
        "image": [_item("hotspot", _FAR_SQUARE)],
    }

    merged, replacement_count = (
        submission_merge.replace_hotspots(base, replacement)
    )

    assert replacement_count == 1
    assert [item["label"] for item in merged["image"]] == [
        "solar_panel",
        "crack",
        "hotspot",
    ]
    assert merged["image"][-1]["points"] == _FAR_SQUARE
    assert base["image"][-1]["points"] == _SQUARE


def test_replace_rejects_different_image_keys() -> None:
    """Rejects submissions that cannot be aligned by image key."""
    with pytest.raises(ValueError, match="image keys differ"):
        submission_merge.replace_hotspots(
            {"left": []},
            {"right": []},
        )
