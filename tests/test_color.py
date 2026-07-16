import numpy as np
import pytest

from fashion_retrieval.indexer.color import name_color, rgb_to_lab, COLOR_ANCHORS


def solid(rgb, n=40):
    """An n*n patch of one color, fully masked in."""
    img = np.tile(np.array(rgb, dtype=np.uint8), (n, n, 1))
    mask = np.ones((n, n), dtype=bool)
    return img, mask


@pytest.mark.parametrize("rgb,expected", [
    ((220, 20, 20), "red"),
    ((20, 40, 200), "blue"),
    ((250, 230, 40), "yellow"),
    ((250, 250, 250), "white"),
    ((10, 10, 10), "black"),
    ((30, 140, 50), "green"),
])
def test_names_solid_colors(rgb, expected):
    img, mask = solid(rgb)
    name, conf = name_color(img, mask)
    assert name == expected
    assert conf > 0.9


def test_ignores_pixels_outside_the_mask():
    """The point of the whole design: only the garment's own pixels count."""
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:, :20] = (220, 20, 20)   # red half
    img[:, 20:] = (20, 40, 200)   # blue half
    mask = np.zeros((40, 40), dtype=bool)
    mask[:, :20] = True           # mask selects ONLY the red half
    name, _ = name_color(img, mask)
    assert name == "red"


def test_multicolor_region_reports_low_confidence():
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:, :20] = (220, 20, 20)
    img[:, 20:] = (20, 40, 200)
    mask = np.ones((40, 40), dtype=bool)
    name, conf = name_color(img, mask)
    assert conf < 0.75  # honest uncertainty rather than a coin-flip label


def test_empty_mask_returns_none():
    img = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.zeros((10, 10), dtype=bool)
    name, conf = name_color(img, mask)
    assert name is None
    assert conf == 0.0


def test_rgb_to_lab_matches_known_values():
    lab = rgb_to_lab(np.array([[[255, 255, 255]]], dtype=np.uint8))
    assert lab[0, 0, 0] == pytest.approx(100.0, abs=0.5)   # L* of white
    assert abs(lab[0, 0, 1]) < 0.5                          # a* ~ 0
    assert abs(lab[0, 0, 2]) < 0.5                          # b* ~ 0


def test_anchor_set_covers_the_eval_queries():
    for needed in ["yellow", "blue", "red", "white"]:
        assert needed in COLOR_ANCHORS
