"""Compositional scoring: bind each query slot to at most one region.

This is what vanilla CLIP cannot do. CLIP compares a query to one global
image vector, so "red shirt with blue pants" and "blue shirt with red
pants" produce nearly identical scores. Here each slot must be satisfied by
a specific region whose OWN pixels carry the requested color, and the
assignment is one-to-one -- so swapping the colors breaks the match.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from fashion_retrieval import config
from fashion_retrieval.schema import GarmentSlot, Region

# Fashionpedia/SegFormer category strings are comma-joined synonym lists
# ("shirt, blouse"). A query says "shirt". Match on membership.
def _symmetric(pairs: list[tuple[str, str]]) -> dict[str, set[str]]:
    """Confusability is mutual: if a shaded blue garment can read as navy, then
    a navy one can read as blue. Declaring pairs once and expanding both ways
    stops colours from silently having no neighbours -- "black" and "teal" had
    none when the map was hand-written per-key, so a "black" query got zero
    credit for a navy region while "navy" got credit for a black one."""
    out: dict[str, set[str]] = {}
    for a, b in pairs:
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


# Colour pairs that shading, fabric, or white balance genuinely confuse.
# Task 2 measured the drift: heavy shading pushes red towards maroon and
# blue towards navy, because chroma collapses with lightness in sRGB.
_COLOR_NEIGHBOURS: dict[str, set[str]] = _symmetric([
    ("red", "maroon"), ("red", "pink"), ("maroon", "brown"),
    ("blue", "navy"), ("blue", "teal"), ("navy", "black"),
    ("green", "olive"), ("green", "teal"),
    ("grey", "black"), ("grey", "white"),
    ("beige", "white"), ("beige", "brown"),
    ("purple", "pink"), ("purple", "navy"),
    ("yellow", "orange"), ("yellow", "beige"),
    ("orange", "brown"),
])

# Colour carries slightly more than category. Category is a coarse gate (the
# region either is a shirt or isn't); colour is the discriminative signal that
# makes binding compositional. The split must also keep a confidently
# wrong-coloured garment strictly below 0.5 -- at an even 0.5/0.5 a red shirt
# scores exactly 0.5 for "blue shirt" on the category term alone, which reads as
# "half right" for a garment that is simply the wrong answer. The two weights
# still sum to 1.0, so an exact match scores 1.0.
_W_CATEGORY = 0.45
_W_COLOR = 0.55
_NEIGHBOUR_CREDIT = 0.65  # must exceed _UNSURE_CREDIT: see _color_score
_UNSURE_CREDIT = 0.5  # a region we can't colour-name shouldn't count as a wrong colour


def category_matches(slot_category: str, region_category: str) -> bool:
    """True when a query's garment word names the region's category."""
    q = slot_category.strip().lower()
    parts = [p.strip().lower() for p in region_category.split(",")]
    if q in parts:
        return True
    # "t-shirt" should hit "top, t-shirt, sweatshirt"; "shirt" must not hit "t-shirt".
    return any(q == p or q in p.split() for p in parts)


def _color_score(want: str | None, got: str | None, confidence: float) -> float:
    """How well a region's colour answers a slot's colour constraint.

    Ordering that must hold at every confidence:
        exact (1.0) > neighbour > abstain (0.5) > wrong (-> 0.0)

    Neighbour credit sits ABOVE abstention deliberately. A region we
    confidently read as "navy" is better evidence for a "blue" query than a
    region we could not name at all -- ranking it below abstention would have
    punished the model for knowing something.
    """
    if want is None:
        return 1.0            # slot doesn't constrain colour
    if got is None:
        return _UNSURE_CREDIT
    if confidence < config.COLOR_PURITY_MIN:
        return _UNSURE_CREDIT  # patterned/multicolour: honest abstention
    if want == got:
        return 1.0
    if got in _COLOR_NEIGHBOURS.get(want, set()):
        # Confident neighbour -> _NEIGHBOUR_CREDIT; unsure -> back toward abstention.
        return _NEIGHBOUR_CREDIT * confidence + _UNSURE_CREDIT * (1 - confidence)
    return (1.0 - confidence) * _UNSURE_CREDIT


def _pair_score(slot: GarmentSlot, region: Region) -> float:
    cat = 1.0 if category_matches(slot.category, region.category) else 0.0
    if cat == 0.0:
        return 0.0  # wrong garment: colour is irrelevant
    return _W_CATEGORY * cat + _W_COLOR * _color_score(slot.color, region.color,
                                                       region.color_confidence)


def bind_score(slots: list[GarmentSlot], regions: list[Region]) -> float:
    """Best one-to-one assignment of slots to regions, averaged over slots.

    One-to-one matters: without it, a single red shirt would satisfy both
    "red shirt" and "red tie" in the same query.
    """
    if not slots or not regions:
        return 0.0
    cost = np.zeros((len(slots), len(regions)))
    for i, s in enumerate(slots):
        for j, r in enumerate(regions):
            cost[i, j] = -_pair_score(s, r)
    rows, cols = linear_sum_assignment(cost)
    total = sum(-cost[i, j] for i, j in zip(rows, cols))
    return float(total / len(slots))  # unmatched slots contribute 0
