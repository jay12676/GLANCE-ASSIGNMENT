"""Name a garment's color from its own pixels.

Why LAB and not RGB: Euclidean distance in LAB approximates perceptual
difference, so nearest-anchor lookup matches human color naming far better
than it does in RGB. Why masked pixels and not the whole image: binding
color to a garment is the point -- a global average would blend the shirt
into the background and make "red shirt with blue pants" unrepresentable.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

# sRGB anchors for the color words a fashion query realistically uses.
COLOR_ANCHORS: dict[str, tuple[int, int, int]] = {
    "black": (16, 16, 16),
    "white": (245, 245, 245),
    "grey": (128, 128, 128),
    "red": (200, 30, 30),
    "maroon": (110, 20, 30),
    "pink": (240, 130, 170),
    "orange": (230, 120, 30),
    "brown": (110, 70, 40),
    "beige": (222, 200, 165),
    "yellow": (240, 220, 50),
    "green": (40, 140, 60),
    "olive": (110, 115, 50),
    "teal": (30, 130, 130),
    "blue": (35, 60, 190),
    "navy": (25, 35, 85),
    "purple": (120, 50, 160),
}

_N_CLUSTERS = 3
_MAX_PIXELS = 4000  # subsample: KMeans on every pixel buys nothing and costs seconds


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB (..., 3) to CIE-LAB (..., 3) under D65."""
    arr = np.asarray(rgb, dtype=np.float64) / 255.0
    lin = _srgb_to_linear(arr)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T
    white = np.array([0.95047, 1.0, 1.08883])
    xyz = xyz / white
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], axis=-1)


_ANCHOR_NAMES = list(COLOR_ANCHORS.keys())
_ANCHOR_LAB = rgb_to_lab(np.array([list(COLOR_ANCHORS.values())], dtype=np.uint8))[0]

# Downweight L* when matching anchors: a crude nod to colour constancy.
# Shading moves lightness far more than it moves hue, and the pairs we most
# need to keep apart -- blue/navy, red/maroon -- differ mainly in L*. With
# equal weights a shaded blue garment names itself "navy". Hue and chroma
# survive illumination changes better, so they should carry more of the
# decision. Achromatic anchors (black/grey/white) all sit at a*=b*=0, so
# they stay separable by L* alone for any weight above zero.
# 0.7 was chosen by checking both failure directions: lower (0.3) starts
# calling shaded blue "purple"; higher (1.0) is the original bug.
_L_WEIGHT = 0.7
_AXIS_WEIGHTS = np.array([_L_WEIGHT, 1.0, 1.0])


def _nearest_anchor(lab: np.ndarray) -> str:
    d = np.linalg.norm((_ANCHOR_LAB - lab) * _AXIS_WEIGHTS, axis=1)
    return _ANCHOR_NAMES[int(np.argmin(d))]


def name_color(image_rgb: np.ndarray, mask: np.ndarray) -> tuple[str | None, float]:
    """Return (color_name, confidence) for the masked pixels of an image.

    Confidence is the share of masked pixels in the dominant cluster. A
    patterned or multi-colored garment yields a low value, which callers
    should treat as "color-agnostic" rather than forcing a wrong label.
    """
    pixels = np.asarray(image_rgb)[np.asarray(mask, dtype=bool)]
    if pixels.size == 0:
        return None, 0.0
    if len(pixels) > _MAX_PIXELS:
        idx = np.random.default_rng(0).choice(len(pixels), _MAX_PIXELS, replace=False)
        pixels = pixels[idx]

    lab = rgb_to_lab(pixels.reshape(-1, 1, 3)).reshape(-1, 3)
    k = min(_N_CLUSTERS, len(np.unique(lab, axis=0)))
    if k < 1:
        return None, 0.0
    if k == 1:
        return _nearest_anchor(lab[0]), 1.0

    km = KMeans(n_clusters=k, n_init=4, random_state=0).fit(lab)
    counts = np.bincount(km.labels_, minlength=k)

    # Aggregate by ANCHOR, not by cluster. Real garments are shaded, so a
    # single perceptual colour is split across several clusters -- a lit red
    # sleeve and its shadow land in different clusters that both mean "red".
    # Scoring per-cluster would report ~1/k confidence for an obviously
    # monochrome garment and, worse, let the darkest cluster win the name
    # (a shaded red garment came out "maroon" at 0.34 confidence, below the
    # colour-agnostic threshold). Summing pixel share per anchor asks the
    # question we actually care about: how much of this garment reads as one
    # colour word?
    share: dict[str, float] = {}
    for centre, count in zip(km.cluster_centers_, counts):
        anchor = _nearest_anchor(centre)
        share[anchor] = share.get(anchor, 0.0) + float(count)

    total = float(counts.sum())
    best = max(share, key=share.get)
    return best, share[best] / total
