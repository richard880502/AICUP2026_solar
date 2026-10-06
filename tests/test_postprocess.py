import numpy as np

from pvdefect.inference.postprocess import polygon_nms


def sq(x, y, w, h):
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)


def test_duplicate_removed_keeps_higher_score():
    keep = polygon_nms([sq(0, 0, 10, 10), sq(1, 0, 10, 10)], [0.6, 0.9])
    assert keep == [1]


def test_adjacent_panels_are_both_kept():
    assert polygon_nms([sq(0, 0, 10, 10), sq(10, 0, 10, 10), sq(0, 10, 10, 10)], [0.9, 0.8, 0.7]) == [0, 1, 2]


def test_fragment_inside_bigger_panel_removed_even_with_low_iou():
    big, frag = sq(0, 0, 100, 100), sq(10, 10, 20, 20)  # IoU 0.04, but fully inside
    assert polygon_nms([big, frag], [0.9, 0.95]) == [1]  # higher score wins
    assert polygon_nms([big, frag], [0.9, 0.95], iomin_thr=2.0) == [0, 1]  # rule can be disabled


def test_partial_overlap_below_both_thresholds_kept():
    assert polygon_nms([sq(0, 0, 10, 10), sq(7, 0, 10, 10)], [0.9, 0.8]) == [0, 1]  # IoU 0.18, IoMin 0.3


def test_empty_and_single():
    assert polygon_nms([], []) == []
    assert polygon_nms([sq(0, 0, 5, 5)], [0.5]) == [0]
