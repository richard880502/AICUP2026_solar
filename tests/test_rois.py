import numpy as np

from pvdefect.preprocessing.build_rois import build_roi, expand_box

SQ = np.array([[100, 60], [200, 60], [200, 160], [100, 160]], np.float32)


def test_expand_box_margin_and_clipping():
    assert expand_box(SQ, 1000, 1000, margin=0.1) == (90, 50, 210, 170)
    x0, y0, x1, y1 = expand_box(np.array([[0, 0], [20, 0], [20, 20]], np.float32), 30, 30, margin=0.5)
    assert x0 == 0 and y0 == 0 and x1 <= 30 and y1 <= 30  # clipped at the border


def test_tiny_polygon_gets_minimum_size():
    x0, y0, x1, y1 = expand_box(np.array([[50, 50], [52, 50], [52, 52], [50, 52]], np.float32), 500, 500)
    assert x1 - x0 >= 32 and y1 - y0 >= 32


def test_overlay_changes_only_inside_polygon_region_and_shapes():
    img = np.full((400, 600, 3), 120, np.uint8)
    r = build_roi(img, SQ, margin=0.2, crop_side=None)
    x0, y0, x1, y1 = r.box
    assert r.crop.shape == (y1 - y0, x1 - x0, 3) == r.overlay.shape
    assert (r.crop == 120).all()  # crop is untouched pixels
    inside = r.overlay[SQ[0, 1].astype(int) - y0 + 10, SQ[0, 0].astype(int) - x0 + 10]
    outside = r.overlay[2, 2]  # corner of the margin, outside the polygon
    assert inside[0] > 120 and tuple(outside) == (120, 120, 120)  # red tint only inside
    assert r.global_view.shape[:2] == (400, 600) or max(r.global_view.shape[:2]) <= 768


def test_crop_side_rescales_and_global_is_downscaled():
    img = np.zeros((1080, 1920, 3), np.uint8)
    r = build_roi(img, SQ, crop_side=448, global_side=768)
    assert max(r.crop.shape[:2]) == 448 and r.crop.shape == r.overlay.shape
    assert max(r.global_view.shape[:2]) == 768
