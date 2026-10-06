import numpy as np
import pytest

from pvdefect.preprocessing.tile_images import clip_box_to_tile, crop, grid_starts, make_tiles


def test_grid_starts_covers_edge_and_small_images():
    assert grid_starts(500, 1024, 768) == [0]
    assert grid_starts(1024, 1024, 768) == [0]
    s = grid_starts(3000, 1024, 768)
    assert s[0] == 0 and s[-1] == 3000 - 1024
    assert s == sorted(set(s))


@pytest.mark.parametrize("h,w,tile,overlap", [(3000, 4000, 1024, 0.25), (1080, 1920, 768, 0.2), (700, 900, 1024, 0.25)])
def test_every_pixel_covered_and_tiles_full_size(h, w, tile, overlap):
    tiles = make_tiles(h, w, tile, overlap)
    cover = np.zeros((h, w), bool)
    for t in tiles:
        assert t.w == min(tile, w) and t.h == min(tile, h)
        cover[t.y0 : t.y1, t.x0 : t.x1] = True
    assert cover.all()


def test_overlap_is_at_least_requested():
    tiles = make_tiles(2048, 4096, 1024, 0.25)
    xs = sorted({t.x0 for t in tiles})
    assert all(b - a <= 768 for a, b in zip(xs, xs[1:]))


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        make_tiles(100, 100, 64, 1.0)


def test_crop_and_clip_box():
    img = np.arange(100 * 100).reshape(100, 100)
    t = make_tiles(100, 100, 40, 0.0)[1]  # x0=40? last tile is shifted back
    assert crop(img, t).shape == (t.h, t.w)
    assert clip_box_to_tile((0, 0, 5, 5), t) is None or t.x0 < 5
    assert clip_box_to_tile((t.x0 - 10, t.y0 + 2, t.x0 + 10, t.y0 + 8), t) == (0, 2, 10, 8)
