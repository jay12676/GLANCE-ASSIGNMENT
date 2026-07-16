"""Natural language query -> ParsedQuery.

Two parsers. The LLM is primary: it generalises to phrasings we never
anticipated, which is what "zero-shot" demands. The rule parser is a
fallback so the repo runs without an API key -- it is deliberately a
degraded path, not an equal, and `ParsedQuery.parser` records which ran.
"""
from __future__ import annotations

import re

from fashion_retrieval.indexer.color import COLOR_ANCHORS
from fashion_retrieval.schema import GarmentSlot, ParsedQuery

_GARMENTS = [
    "raincoat", "trench coat", "overcoat", "blazer", "cardigan", "hoodie", "sweatshirt",
    "sweater", "jumper", "t-shirt", "tshirt", "tee", "shirt", "blouse", "top", "tank top",
    "jacket", "coat", "vest", "waistcoat", "dress", "gown", "skirt", "pants", "trousers",
    "jeans", "shorts", "leggings", "jumpsuit", "suit", "tie", "bow tie", "scarf", "hat",
    "cap", "shoes", "boots", "sneakers", "bag", "belt", "glasses", "sunglasses", "gloves",
]
# Longest-first so "t-shirt" wins over "shirt" and "bow tie" over "tie".
_GARMENTS.sort(key=len, reverse=True)

_COLOR_WORDS = dict.fromkeys(COLOR_ANCHORS)
_COLOR_SYNONYMS = {
    "gray": "grey", "crimson": "red", "scarlet": "red", "burgundy": "maroon",
    "cream": "beige", "tan": "beige", "khaki": "olive", "gold": "yellow",
    "silver": "grey", "charcoal": "grey", "denim": "blue", "turquoise": "teal",
}

_SCENES = {
    "office": ["office", "workplace", "boardroom", "meeting room", "desk", "corporate"],
    "street": ["street", "city", "urban", "sidewalk", "downtown", "pavement"],
    "park": ["park", "bench", "garden", "outdoors", "lawn", "picnic"],
    "home": ["home", "house", "living room", "kitchen", "bedroom", "sofa", "couch"],
    "studio": ["studio", "runway", "catwalk", "backdrop"],
}

_FORMAL = ["formal", "business", "professional", "office", "corporate", "smart",
           "elegant", "suit", "tie", "blazer"]
_CASUAL = ["casual", "weekend", "relaxed", "everyday", "streetwear", "comfy",
           "hoodie", "jeans", "sneakers"]

_MODIFIERS = {"bright", "dark", "light", "pale", "deep", "vivid", "muted", "pastel", "neon"}


def _canonical_color(word: str) -> str | None:
    w = word.lower()
    if w in _COLOR_WORDS:
        return w
    return _COLOR_SYNONYMS.get(w)


def parse_with_rules(query: str) -> ParsedQuery:
    """Bind colors to garments by proximity: the nearest color word to the
    left of a garment, skipping modifiers like "bright"."""
    text = query.lower()
    tokens = re.findall(r"[a-z\-]+", text)

    garments: list[GarmentSlot] = []
    consumed: set[int] = set()
    for phrase in _GARMENTS:
        parts = phrase.split()
        n = len(parts)
        for i in range(len(tokens) - n + 1):
            if tokens[i:i + n] != parts:
                continue
            if any(j in consumed for j in range(i, i + n)):
                continue
            consumed.update(range(i, i + n))
            color = None
            for k in range(i - 1, max(-1, i - 4), -1):  # look left, skipping modifiers
                if tokens[k] in _MODIFIERS:
                    continue
                c = _canonical_color(tokens[k])
                if c:
                    color = c
                    break
                break  # a non-color, non-modifier word breaks the binding
            garments.append(GarmentSlot(category=phrase, color=color))
            break

    scene = next((name for name, kws in _SCENES.items()
                  if any(re.search(rf"\b{re.escape(k)}\b", text) for k in kws)), None)

    n_formal = sum(w in tokens for w in _FORMAL)
    n_casual = sum(w in tokens for w in _CASUAL)
    formality = None
    if n_formal or n_casual:
        formality = n_formal / (n_formal + n_casual)

    return ParsedQuery(raw=query, garments=garments, scene=scene,
                       formality=formality, parser="rules")
