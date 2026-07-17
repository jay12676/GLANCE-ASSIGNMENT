"""Build evaluation queries from ground truth.

Two families:
- Attribute queries ("a blue shirt") measure ordinary retrieval quality.
- Compositional pairs are the point. For an image with a red shirt and blue
  pants we ask both "a red shirt and blue pants" and the swap. Both queries
  contain identical words, so a bag-of-words model scores them the same;
  only a system that binds colour to garment can separate them.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from fashion_retrieval import config

_UPPER = {"shirt, blouse", "top, t-shirt, sweatshirt", "sweater", "cardigan", "jacket", "vest"}
_LOWER = {"pants", "shorts", "skirt"}


@dataclass
class Query:
    text: str
    relevant: set[str]
    kind: str


@dataclass
class CompositionalPair:
    image_id: str
    correct_query: str
    swapped_query: str
    upper: tuple[str, str]  # (category, colour)
    lower: tuple[str, str]


def simple_name(category: str) -> str:
    """'shirt, blouse' -> 'shirt'. Queries use single words."""
    return category.split(",")[0].strip()


def load_labels(path=None) -> dict:
    p = path or (config.CACHE / "color_ground_truth.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def build_attribute_queries(labels: dict, min_support: int = 3,
                            min_area_frac: float = 0.02) -> list[Query]:
    groups: dict[tuple[str, str], set[str]] = {}
    for image_id, regions in labels.items():
        for r in regions:
            if r["area_frac"] < min_area_frac:
                continue
            groups.setdefault((r["color"], simple_name(r["category"])), set()).add(image_id)
    return [Query(text=f"a {color} {garment}", relevant=imgs, kind="attribute")
            for (color, garment), imgs in sorted(groups.items())
            if len(imgs) >= min_support]


def build_compositional_pairs(labels: dict, min_area_frac: float = 0.02
                              ) -> list[CompositionalPair]:
    pairs = []
    for image_id, regions in labels.items():
        big = [r for r in regions if r["area_frac"] >= min_area_frac]
        upper = next((r for r in big if r["category"] in _UPPER), None)
        lower = next((r for r in big if r["category"] in _LOWER), None)
        if not upper or not lower or upper["color"] == lower["color"]:
            continue
        u, l = simple_name(upper["category"]), simple_name(lower["category"])
        cu, cl = upper["color"], lower["color"]
        pairs.append(CompositionalPair(
            image_id=image_id,
            correct_query=f"a {cu} {u} and {cl} {l}",
            swapped_query=f"a {cl} {u} and {cu} {l}",
            upper=(u, cu), lower=(l, cl)))
    return pairs
