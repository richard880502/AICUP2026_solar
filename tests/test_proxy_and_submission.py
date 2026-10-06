import json
from pathlib import Path

import pytest

from pvdefect.evaluation.proxy_metric import score, to_polygon
from pvdefect.inference.submission import obj, official_check, write_submission

SQ = [[0, 0], [10, 0], [10, 10], [0, 10]]
MAKE_SUB = Path(__file__).parents[1] / "data/raw/9_16_train_set/make_submission.py"


def test_two_point_polygon_is_diagonal_rectangle():
    assert to_polygon([[10, 10], [0, 0]]).area == 100


def test_perfect_and_all_predictions_count_in_precision():
    gt = {"a": [{"label": "crack", "points": SQ}]}
    assert score(gt, gt)["per_class"]["crack"]["f1"] == 1.0
    noisy = {"a": [{"label": "crack", "points": SQ}, {"label": "crack", "points": [[50, 50], [60, 50], [60, 60]]}]}
    r = score(noisy, gt)["per_class"]["crack"]
    assert r["precision"] == 0.5 and r["recall"] == 1.0


def test_one_to_one_matching_and_class_awareness():
    gt = {"a": [{"label": "crack", "points": SQ}]}
    dup = {"a": [{"label": "crack", "points": SQ}, {"label": "crack", "points": SQ}]}
    assert score(dup, gt)["per_class"]["crack"]["tp"] == 1
    wrong_cls = {"a": [{"label": "hotspot", "points": SQ}]}
    assert score(wrong_cls, gt)["per_class"]["crack"]["recall"] == 0.0


def test_missing_image_counts_as_misses():
    gt = {"a": [{"label": "solar_panel", "points": SQ}]}
    assert score({}, gt)["per_class"]["solar_panel"]["recall"] == 0.0


def test_iou_threshold():
    gt = {"a": [{"label": "crack", "points": SQ}]}
    shifted = {"a": [{"label": "crack", "points": [[5, 0], [15, 0], [15, 10], [5, 10]]}]}  # IoU = 1/3
    assert score(shifted, gt, iou_thr=0.5)["per_class"]["crack"]["tp"] == 0
    assert score(shifted, gt, iou_thr=0.3)["per_class"]["crack"]["tp"] == 1


@pytest.mark.skipif(not MAKE_SUB.exists(), reason="competition data not extracted")
def test_written_submission_passes_official_checker(tmp_path):
    keys = ["test/EO/image/test_001.jpg", "test/IR/image/test_001.jpg"]
    preds = {keys[0]: [obj("solar_panel", SQ), obj("crack", SQ, "面板破裂")], keys[1]: [obj("hotspot", SQ, "異常發熱")]}
    p = tmp_path / "s.json"
    write_submission(preds, keys, p)
    assert official_check(p, MAKE_SUB, keys) == []
    assert "reason" not in json.loads(p.read_text())[keys[0]][0]
    bad = {keys[0]: [{"label": "tree", "points": SQ}]}
    write_submission(bad, keys, p)
    assert official_check(p, MAKE_SUB, keys) != []


def test_write_submission_rejects_unknown_keys(tmp_path):
    with pytest.raises(KeyError):
        write_submission({"nope": []}, ["k"], tmp_path / "s.json")
