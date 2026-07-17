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


def shaded(rgb, n=80, lo=0.35, hi=1.0):
    """One colour under a lighting gradient -- what a real garment photo looks like."""
    grad = np.tile(np.linspace(lo, hi, n)[:, None], (1, n))  # (n, n) brightness ramp
    img = np.stack([(c * grad).astype(np.uint8) for c in rgb], axis=-1)
    assert img.shape == (n, n, 3)
    return img, np.ones((n, n), dtype=bool)


@pytest.mark.parametrize("rgb,expected", [
    ((200, 30, 30), "red"),
    ((35, 60, 190), "blue"),    # named itself "navy" before L* was downweighted
    ((40, 140, 60), "green"),
])
def test_shaded_garment_keeps_its_true_color_name(rgb, expected):
    """Regression: shading moves L*, and blue/navy and red/maroon differ mainly
    in L*, so an equal-weighted anchor match renamed lit garments by their
    shadows."""
    name, _ = name_color(*shaded(rgb, lo=0.5))
    assert name == expected


def test_extreme_shading_drifts_to_the_darker_anchor():
    """Documents a real limit rather than pretending it away. Under 35%-100%
    shading a red garment averages rgb(135,20,20), which genuinely reads as
    maroon -- chroma collapses along with lightness in sRGB, so no L* weight
    rescues it. Scoring handles this with red<->maroon neighbour credit
    instead (see retriever/score.py)."""
    name, _ = name_color(*shaded((200, 30, 30), lo=0.35))
    assert name in {"red", "maroon"}


def test_true_maroon_is_not_renamed_red():
    """The L* downweight must not collapse maroon into red -- both are real
    query words."""
    img, mask = solid((110, 20, 30))
    assert name_color(img, mask)[0] == "maroon"


def test_achromatic_colors_survive_the_l_downweight():
    """black/grey/white are separable ONLY by lightness, so downweighting L*
    could plausibly have broken them."""
    assert name_color(*solid((10, 10, 10)))[0] == "black"
    assert name_color(*solid((128, 128, 128)))[0] == "grey"
    assert name_color(*solid((250, 250, 250)))[0] == "white"


def test_shaded_garment_stays_above_the_agnostic_threshold():
    """Regression: per-cluster confidence gave a monochrome shaded garment ~1/k,
    dropping it below COLOR_PURITY_MIN and discarding the colour signal the
    whole design depends on."""
    from fashion_retrieval import config
    for rgb in [(200, 30, 30), (35, 60, 190), (40, 140, 60)]:
        _, conf = name_color(*shaded(rgb))
        assert conf > config.COLOR_PURITY_MIN, f"{rgb} shaded -> conf {conf}"


def test_shading_still_scores_below_a_flat_color():
    """Confidence must remain informative, not just clear the bar."""
    flat_conf = name_color(*solid((200, 30, 30)))[1]
    shaded_conf = name_color(*shaded((200, 30, 30)))[1]
    assert flat_conf >= shaded_conf


def test_genuinely_two_colored_region_still_reports_low_confidence():
    """The fix must not make everything look confident -- a real two-colour
    region must still abstain."""
    from fashion_retrieval import config
    img = np.zeros((40, 40, 3), dtype=np.uint8)
    img[:, :20] = (220, 20, 20)
    img[:, 20:] = (20, 40, 200)
    _, conf = name_color(img, np.ones((40, 40), dtype=bool))
    assert conf < 0.75
    assert conf <= 0.6  # roughly half the pixels are the other colour
