import numpy as np

from pvdefect.inference.merge import Instance, merge_instances, overlap, shift_to_global


def box_inst(x0, y0, w, h, score=0.9, cls=0):
    return Instance(np.ones((h, w), bool), x0, y0, score, cls)


def test_overlap_metrics():
    a, b = box_inst(0, 0, 10, 10), box_inst(5, 0, 10, 10)
    assert overlap(a, b, "iou") == 50 / 150
    assert overlap(a, b, "iomin") == 0.5
    assert overlap(a, box_inst(50, 50, 5, 5), "iou") == 0.0


def test_nms_keeps_higher_score_only():
    a, b = box_inst(0, 0, 10, 10, score=0.9), box_inst(1, 0, 10, 10, score=0.6)
    out = merge_instances([b, a], thr=0.5)
    assert len(out) == 1 and out[0].score == 0.9


def test_classwise_by_default_agnostic_on_request():
    a, b = box_inst(0, 0, 10, 10, cls=0), box_inst(0, 0, 10, 10, cls=1, score=0.5)
    assert len(merge_instances([a, b])) == 2
    assert len(merge_instances([a, b], class_agnostic=True)) == 1


def test_union_stitches_crack_cut_by_tile_border():
    # one long crack seen as two overlapping halves from neighbouring tiles
    left, right = box_inst(0, 5, 60, 2, score=0.8), box_inst(40, 5, 60, 2, score=0.7)
    assert len(merge_instances([left, right], thr=0.5, metric="iou", action="suppress")) == 2  # IoU too low
    out = merge_instances([left, right], thr=0.3, metric="iomin", action="union")
    assert len(out) == 1
    assert out[0].box == (0, 5, 100, 7) and out[0].area == 200 and out[0].score == 0.8


def test_disjoint_instances_untouched_and_input_not_mutated():
    a = box_inst(0, 0, 5, 5)
    out = merge_instances([a, box_inst(50, 50, 5, 5)])
    assert len(out) == 2 and out[0] is not a


def test_shift_to_global():
    g = shift_to_global(box_inst(3, 4, 5, 5), 100, 200)
    assert (g.x0, g.y0) == (103, 204)
