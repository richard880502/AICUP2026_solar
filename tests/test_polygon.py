import numpy as np

from pvdefect.inference.polygon import PolygonParams, mask_to_polygons, polygons_to_mask


def _iou(a, b):
    return (a & b).sum() / (a | b).sum()


def test_rectangle_roundtrip():
    m = np.zeros((100, 100), bool)
    m[20:60, 30:80] = True
    polys = mask_to_polygons(m)
    assert len(polys) == 1 and len(polys[0]) == 4
    assert _iou(m, polygons_to_mask(polys, 100, 100)) > 0.95


def test_float_mask_uses_threshold():
    p = np.zeros((50, 50), np.float32)
    p[10:30, 10:30] = 0.4
    assert mask_to_polygons(p, PolygonParams(mask_threshold=0.5)) == []
    assert len(mask_to_polygons(p, PolygonParams(mask_threshold=0.3))) == 1


def test_min_area_and_ordering():
    m = np.zeros((100, 100), bool)
    m[5:8, 5:8] = True  # 9 px^2 contour area is < 16
    m[20:50, 20:50] = True
    m[70:80, 70:80] = True
    polys = mask_to_polygons(m, PolygonParams(min_area=16))
    assert len(polys) == 2
    assert polys[0].min() >= 19  # largest first


def test_max_polygons():
    m = np.zeros((100, 100), bool)
    m[10:30, 10:30] = True
    m[60:90, 60:90] = True
    assert len(mask_to_polygons(m, PolygonParams(max_polygons=1))) == 1


def test_fit_quad_and_simplify():
    from pvdefect.inference.polygon import fit_quad, simplify

    ring = np.array([[0, 0], [5, 0.2], [10, 0], [10, 5], [10, 10], [5, 9.8], [0, 10], [0, 5]], np.float32)
    q = fit_quad(ring)
    assert q.shape == (4, 2)
    assert abs(cv2_area(q) - 100) < 3
    assert len(simplify(ring, 0.05)) < len(ring)
    tiny = np.array([[0, 0], [1, 0], [1, 1]], np.float32)
    assert len(simplify(tiny, 5.0)) == 3  # never collapses below a polygon


def cv2_area(p):
    import cv2

    return cv2.contourArea(p)


def test_empty_mask():
    assert mask_to_polygons(np.zeros((10, 10), bool)) == []
