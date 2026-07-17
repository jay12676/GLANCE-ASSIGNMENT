"""Natural language query -> ParsedQuery.

Two parsers. The LLM is primary: it generalises to phrasings we never
anticipated, which is what "zero-shot" demands. The rule parser is a
fallback so the repo runs without an API key -- it is deliberately a
degraded path, not an equal, and `ParsedQuery.parser` records which ran.
"""
from __future__ import annotations

import re

from fashion_retrieval import config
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

    # Collect (position, slot) so results come out in QUERY order. Iterating
    # _GARMENTS (sorted longest-first, so "t-shirt" beats "shirt") would
    # otherwise order slots by word length, which reads as arbitrary.
    found: list[tuple[int, GarmentSlot]] = []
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
            found.append((i, GarmentSlot(category=phrase, color=color)))
            # No break: keep scanning. Breaking here capped each category at one
            # slot, so "a red shirt and a blue shirt" silently lost the blue one
            # -- dropping half of exactly the compositional query this project
            # exists to answer.
    garments = [slot for _, slot in sorted(found, key=lambda p: p[0])]

    # Score every scene by keyword hits and take the best. `next(...)` returned
    # the first match in dict order instead, so "walking on a city street to the
    # office" resolved to office purely because office is declared first.
    hits = {name: sum(bool(re.search(rf"\b{re.escape(k)}\b", text)) for k in kws)
            for name, kws in _SCENES.items()}
    best = max(hits, key=hits.get)
    scene = best if hits[best] else None

    n_formal = sum(w in tokens for w in _FORMAL)
    n_casual = sum(w in tokens for w in _CASUAL)
    formality = None
    if n_formal or n_casual:
        formality = n_formal / (n_formal + n_casual)

    return ParsedQuery(raw=query, garments=garments, scene=scene,
                       formality=formality, parser="rules")


_PARSE_SCHEMA = {
    "type": "object",
    "properties": {
        "garments": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "color": {"type": ["string", "null"]},
                },
                "required": ["category", "color"],
                "additionalProperties": False,
            },
        },
        "scene": {"type": ["string", "null"],
                  "enum": ["office", "street", "park", "home", "studio", "runway", None]},
        "formality": {"type": ["number", "null"]},
    },
    "required": ["garments", "scene", "formality"],
    "additionalProperties": False,
}

_PARSE_PROMPT = """Extract structured search constraints from a fashion image query.

Query: "{query}"

Rules:
- One entry per garment mentioned. Use a single common noun: "shirt", "tie",
  "raincoat", "pants", "dress".
- Bind each colour to the garment it modifies. "a red tie and a white shirt"
  means the tie is red and the shirt is white -- never swap them.
- color must be one of: {colors}. If the query names no colour for a garment,
  or names one outside that list, use null.
- scene: office, street, park, home, studio, runway, or null.
- formality: 0.0 (very casual) to 1.0 (very formal), or null if not implied.
  "business attire" ~ 0.9. "casual weekend" ~ 0.1.
- Infer implied garments from style words only when strongly implied. Do not invent.

Return JSON only."""


def parse_query(query: str, llm=None) -> ParsedQuery:
    """Parse with the LLM, falling back to rules on any failure."""
    if llm is None:
        return parse_with_rules(query)
    try:
        raw = llm.json(
            _PARSE_PROMPT.format(query=query, colors=", ".join(sorted(_COLOR_WORDS))),
            _PARSE_SCHEMA,
        )
        return _validate(query, raw)
    except Exception:
        return parse_with_rules(query)


def _validate(query: str, raw: dict) -> ParsedQuery:
    """Trust nothing the model returns; a bad parse must degrade, not corrupt."""
    if not isinstance(raw, dict) or "garments" not in raw:
        raise ValueError("missing garments")
    garments = []
    for g in raw["garments"]:
        cat = str(g["category"]).strip().lower()
        if not cat:
            continue
        color = g.get("color")
        color = _canonical_color(str(color)) if color else None
        garments.append(GarmentSlot(category=cat, color=color))

    # Validate against config.SCENE_NAMES -- the vocabulary the INDEX is tagged
    # with -- not against _SCENES, which is only the rule parser's keyword table.
    # They differ: _SCENES has no "runway", so the LLM was told runway was legal,
    # returned it, and had it silently dropped here.
    scene = raw.get("scene")
    scene = str(scene).lower() if scene in config.SCENE_NAMES else None

    formality = raw.get("formality")
    if formality is not None:
        formality = min(1.0, max(0.0, float(formality)))

    return ParsedQuery(raw=query, garments=garments, scene=scene,
                       formality=formality, parser="llm")
