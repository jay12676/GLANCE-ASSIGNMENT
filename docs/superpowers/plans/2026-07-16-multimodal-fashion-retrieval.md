# Multimodal Fashion & Context Retrieval — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a text-to-image retrieval system over ~1,400 fashion/context images that beats vanilla CLIP on compositional queries by binding color to garment regions rather than to a global image vector.

**Architecture:** Two-stage retrieval. Stage 1 is FashionCLIP dense ANN recall over the whole corpus (top-100) — this is the part that scales to 1M. Stage 2 reranks only those 100 by parsing the query into typed slots and binding each slot to a segmented garment region via Hungarian matching, plus scene and formality terms. Index time produces a structured record per image: garment regions with LAB-derived colors and FashionCLIP embeddings, a scene embedding, and a VLM caption.

**Tech Stack:** Python 3.12, PyTorch (CUDA), `transformers`, FashionCLIP (`patrickjohncyh/fashion-clip`), SegFormer (`sayeed99/segformer-b3-fashion`), Qdrant local mode, OpenRouter (Gemini Flash / Flash Lite) via the OpenAI SDK, pytest.

**Environment:** venv at `.venv/`. Run everything as `./.venv/Scripts/python.exe -m ...`.

---

## File Structure

```
fashion_retrieval/
  config.py              Paths, model IDs, scoring weights, vocabularies. No logic.
  schema.py              Dataclasses: Region, ImageRecord, GarmentSlot, ParsedQuery.
  llm.py                 OpenRouter client + structured-JSON helper. Single API chokepoint.

  indexer/
    fashionpedia.py      Extract the 1,158 annotated images + GT masks/categories.
    openverse.py         Fetch CC-licensed context images.
    corpus.py            Merge sources into one manifest.
    segment.py           SegFormer -> garment masks.
    color.py             Masked pixels -> LAB clustering -> color name. Pure functions.
    embed.py             FashionCLIP image/text embedding. Batched.
    scene.py             Scene label + formality via zero-shot CLIP.
    caption.py           VLM captions via OpenRouter.
    store.py             Qdrant wrapper. Only module that talks to the DB.
    build.py             Orchestrates the passes. Resumable.

  retriever/
    parse.py             Query -> ParsedQuery. LLM primary, rule-based fallback.
    score.py             Slot<->region binding (Hungarian) + scene/formality terms.
    search.py            Two-stage retrieval.

  evaluation/
    label_colors.py      VLM color labels over GT-mask crops.
    ground_truth.py      Build query->relevant-image-set from GT.
    baselines.py         Vanilla CLIP and FashionCLIP-only retrievers.
    metrics.py           P@k, MRR.
    benchmark.py         Run all systems, emit results table.
    figures.py           Result grids + comparison charts.

  cli.py                 Entry points: index, search, evaluate.
tests/                   Mirrors the above.
```

**Boundary rules:** `color.py`, `score.py`, `metrics.py`, and `parse.py`'s fallback are pure — no I/O, no models — so they're unit-testable without a GPU. `store.py` is the only Qdrant consumer. `llm.py` is the only OpenRouter consumer. Nothing hardcodes a path or a query; it all comes from `config.py`.

---

## Task 1: Config and schema

**Files:**
- Create: `fashion_retrieval/__init__.py`, `fashion_retrieval/config.py`, `fashion_retrieval/schema.py`
- Test: `tests/test_schema.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_schema.py
from fashion_retrieval.schema import Region, ImageRecord, GarmentSlot, ParsedQuery


def test_region_roundtrips_through_dict():
    r = Region(category="shirt", color="blue", color_confidence=0.8,
               embedding=[0.1] * 512, bbox=(0, 0, 10, 10), area_frac=0.25)
    assert Region.from_dict(r.to_dict()) == r


def test_image_record_holds_regions_and_scene():
    rec = ImageRecord(image_id="a1", path="data/x.jpg", source="fashionpedia",
                      regions=[], scene_embedding=[0.0] * 512, global_embedding=[0.0] * 512,
                      scene_label="park", formality=0.2, caption="a person")
    assert rec.image_id == "a1"
    assert rec.regions == []


def test_parsed_query_defaults_are_empty_not_none():
    q = ParsedQuery(raw="a red shirt")
    assert q.garments == []
    assert q.scene is None
    assert q.formality is None


def test_garment_slot_allows_color_free_garment():
    s = GarmentSlot(category="shirt", color=None)
    assert s.color is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_schema.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fashion_retrieval'`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/__init__.py
```

```python
# fashion_retrieval/schema.py
"""Data contracts shared by the indexer, retriever, and evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass(eq=True)
class Region:
    """One garment region detected in an image."""
    category: str
    color: Optional[str]
    color_confidence: float
    embedding: list[float]
    bbox: tuple[int, int, int, int]  # x, y, w, h
    area_frac: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Region":
        d = dict(d)
        d["bbox"] = tuple(d["bbox"])
        return cls(**d)


@dataclass
class ImageRecord:
    """Everything the indexer knows about one image."""
    image_id: str
    path: str
    source: str  # "fashionpedia" | "openverse"
    regions: list[Region]
    scene_embedding: list[float]
    global_embedding: list[float]
    scene_label: Optional[str]
    formality: Optional[float]
    caption: Optional[str]
    attribution: Optional[dict] = None  # license/creator for CC images


@dataclass
class GarmentSlot:
    """A garment the query asks for, optionally constrained to a color."""
    category: str
    color: Optional[str] = None


@dataclass
class ParsedQuery:
    """Structured form of a natural-language query."""
    raw: str
    garments: list[GarmentSlot] = field(default_factory=list)
    scene: Optional[str] = None
    formality: Optional[float] = None
    parser: str = "none"  # "llm" | "rules"
```

```python
# fashion_retrieval/config.py
"""Single source of truth for paths, model IDs, weights, and vocabularies."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
IMAGES = DATA / "images"
QDRANT_PATH = DATA / "qdrant"
CACHE = DATA / "cache"
OUTPUTS = ROOT / "outputs"

FASHIONPEDIA_ZIP = RAW / "val_test2020.zip"
FASHIONPEDIA_ANN = RAW / "instances_attributes_val2020.json"

# Models
FASHION_CLIP_ID = "patrickjohncyh/fashion-clip"
VANILLA_CLIP_ID = "openai/clip-vit-base-patch32"
SEGFORMER_ID = "sayeed99/segformer-b3-fashion"  # hyphens: the underscore variant is a different model
EMBED_DIM = 512

# OpenRouter
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
PARSER_MODEL = "google/gemini-2.5-flash-lite"
CAPTION_MODEL = "google/gemini-2.5-flash"

# Retrieval
RECALL_K = 100  # Stage 1 candidates. Fixed: this is what bounds Stage 2 cost at any corpus size.
DEFAULT_TOP_K = 5

# Stage 2 scoring weights. Chosen once; never tuned per query.
W_RECALL = 0.30
W_BINDING = 0.45
W_SCENE = 0.15
W_FORMALITY = 0.10

MIN_REGION_AREA_FRAC = 0.005  # ignore specks
COLOR_PURITY_MIN = 0.35       # below this the region is treated as color-agnostic

SCENE_LABELS = ["an office interior", "an urban street", "a park", "a home interior",
                "a studio backdrop", "a runway"]
SCENE_NAMES = ["office", "street", "park", "home", "studio", "runway"]

FORMALITY_PROMPTS = ("formal professional business attire", "casual relaxed everyday clothing")

OPENVERSE_API = "https://api.openverse.org/v1/images/"
OPENVERSE_LICENSES = "cc0,by"
CONTEXT_QUERIES = {
    "office": ["people working modern office", "business meeting office interior",
               "person at desk office"],
    "street": ["person walking city street", "people urban street fashion",
               "pedestrian crossing street city"],
    "park": ["person sitting park bench", "people walking in park",
             "friends picnic park outdoors"],
    "home": ["person relaxing at home living room", "people at home kitchen",
             "person reading sofa home"],
}
CONTEXT_TARGET_PER_BUCKET = 75
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_schema.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/ tests/test_schema.py
git commit -m "feat: add config and data schema"
```

---

## Task 2: Color naming from masked pixels

This is the mechanism the whole submission rests on. It is a pure function over pixels, so it is fully unit-testable.

**Files:**
- Create: `fashion_retrieval/indexer/__init__.py`, `fashion_retrieval/indexer/color.py`
- Test: `tests/test_color.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_color.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_color.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fashion_retrieval.indexer'`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/__init__.py
```

```python
# fashion_retrieval/indexer/color.py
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


def _nearest_anchor(lab: np.ndarray) -> str:
    return _ANCHOR_NAMES[int(np.argmin(np.linalg.norm(_ANCHOR_LAB - lab, axis=1)))]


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
    dominant = int(np.argmax(counts))
    confidence = float(counts[dominant] / counts.sum())
    return _nearest_anchor(km.cluster_centers_[dominant]), confidence
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_color.py -v`
Expected: PASS (11 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/indexer/ tests/test_color.py
git commit -m "feat: add LAB color naming from masked garment pixels"
```

---

## Task 3: Slot-to-region binding score

The compositional mechanism. Pure function, no models — testable directly.

**Files:**
- Create: `fashion_retrieval/retriever/__init__.py`, `fashion_retrieval/retriever/score.py`
- Test: `tests/test_score.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_score.py
from fashion_retrieval.schema import GarmentSlot, ParsedQuery, Region
from fashion_retrieval.retriever.score import bind_score, category_matches


def region(cat, color, conf=1.0, area=0.2):
    return Region(category=cat, color=color, color_confidence=conf,
                  embedding=[0.0] * 512, bbox=(0, 0, 1, 1), area_frac=area)


def test_exact_color_and_category_match_scores_high():
    q = [GarmentSlot("shirt", "blue")]
    assert bind_score(q, [region("shirt", "blue")]) > 0.9


def test_right_garment_wrong_color_scores_low():
    q = [GarmentSlot("shirt", "blue")]
    assert bind_score(q, [region("shirt", "red")]) < 0.5


def test_compositional_swap_is_separated():
    """THE test. Same garments, same colors, different assignment."""
    correct = [region("shirt", "red"), region("pants", "blue")]
    swapped = [region("shirt", "blue"), region("pants", "red")]
    q = [GarmentSlot("shirt", "red"), GarmentSlot("pants", "blue")]
    assert bind_score(q, correct) - bind_score(q, swapped) > 0.4


def test_binding_is_order_invariant():
    q = [GarmentSlot("shirt", "red"), GarmentSlot("pants", "blue")]
    a = bind_score(q, [region("shirt", "red"), region("pants", "blue")])
    b = bind_score(q, [region("pants", "blue"), region("shirt", "red")])
    assert a == b


def test_one_region_cannot_satisfy_two_slots():
    """A single red shirt must not answer 'red shirt and red tie'."""
    q = [GarmentSlot("shirt", "red"), GarmentSlot("tie", "red")]
    one = bind_score(q, [region("shirt", "red")])
    two = bind_score(q, [region("shirt", "red"), region("tie", "red")])
    assert two > one


def test_low_color_confidence_region_is_not_penalised_as_a_mismatch():
    q = [GarmentSlot("shirt", "blue")]
    unsure = bind_score(q, [region("shirt", "red", conf=0.2)])
    wrong = bind_score(q, [region("shirt", "red", conf=1.0)])
    assert unsure > wrong


def test_colorless_slot_matches_on_category_alone():
    q = [GarmentSlot("jacket", None)]
    assert bind_score(q, [region("jacket", "green")]) > 0.9


def test_no_regions_scores_zero():
    assert bind_score([GarmentSlot("shirt", "red")], []) == 0.0


def test_no_slots_is_neutral():
    assert bind_score([], [region("shirt", "red")]) == 0.0


def test_category_synonyms_match():
    assert category_matches("shirt", "shirt, blouse")
    assert category_matches("t-shirt", "top, t-shirt, sweatshirt")
    assert not category_matches("shirt", "pants")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_score.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'fashion_retrieval.retriever'`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/retriever/__init__.py
```

```python
# fashion_retrieval/retriever/score.py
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

from fashion_retrieval.schema import GarmentSlot, Region

# Fashionpedia/SegFormer category strings are comma-joined synonym lists
# ("shirt, blouse"). A query says "shirt". Match on membership.
_COLOR_NEIGHBOURS: dict[str, set[str]] = {
    "red": {"maroon", "pink"},
    "maroon": {"red", "brown"},
    "blue": {"navy", "teal"},
    "navy": {"blue", "black"},
    "green": {"olive", "teal"},
    "grey": {"black", "white"},
    "beige": {"white", "brown"},
    "brown": {"beige", "maroon"},
    "purple": {"pink", "navy"},
    "yellow": {"orange", "beige"},
    "orange": {"yellow", "brown"},
    "pink": {"red", "purple"},
}

_W_CATEGORY = 0.5
_W_COLOR = 0.5
_NEIGHBOUR_CREDIT = 0.45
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
    if want is None:
        return 1.0            # slot doesn't constrain colour
    if got is None:
        return _UNSURE_CREDIT
    if confidence < 0.35:
        return _UNSURE_CREDIT  # patterned/multicolour: honest abstention
    if want == got:
        return 1.0
    if got in _COLOR_NEIGHBOURS.get(want, set()):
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_score.py -v`
Expected: PASS (10 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/retriever/ tests/test_score.py
git commit -m "feat: add Hungarian slot-to-region binding score"
```

---

## Task 4: Rule-based query parser (the no-key fallback)

**Files:**
- Create: `fashion_retrieval/retriever/parse.py`
- Test: `tests/test_parse_rules.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_parse_rules.py
from fashion_retrieval.retriever.parse import parse_with_rules


def test_binds_adjacent_color_to_its_garment():
    q = parse_with_rules("a person in a bright yellow raincoat")
    assert len(q.garments) == 1
    assert q.garments[0].category == "raincoat"
    assert q.garments[0].color == "yellow"


def test_binds_two_colors_to_the_right_garments():
    q = parse_with_rules("a red tie and a white shirt")
    got = {(g.category, g.color) for g in q.garments}
    assert got == {("tie", "red"), ("shirt", "white")}


def test_extracts_scene():
    q = parse_with_rules("professional business attire inside a modern office")
    assert q.scene == "office"


def test_extracts_formality():
    formal = parse_with_rules("professional business attire in an office")
    casual = parse_with_rules("casual weekend outfit for a city walk")
    assert formal.formality is not None and formal.formality > 0.7
    assert casual.formality is not None and casual.formality < 0.3


def test_park_bench_query():
    q = parse_with_rules("someone wearing a blue shirt sitting on a park bench")
    assert q.scene == "park"
    assert ("shirt", "blue") in {(g.category, g.color) for g in q.garments}


def test_garment_without_color_is_kept():
    q = parse_with_rules("a person in a jacket")
    assert q.garments[0].category == "jacket"
    assert q.garments[0].color is None


def test_records_which_parser_ran():
    assert parse_with_rules("a red shirt").parser == "rules"


def test_unknown_words_do_not_crash():
    q = parse_with_rules("xyzzy plugh frobnicate")
    assert q.garments == []
    assert q.scene is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_parse_rules.py -v`
Expected: FAIL — `ImportError: cannot import name 'parse_with_rules'`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/retriever/parse.py
"""Natural language query -> ParsedQuery.

Two parsers. The LLM is primary: it generalises to phrasings we never
anticipated, which is what "zero-shot" demands. The rule parser is a
fallback so the repo runs without an API key -- it is deliberately a
degraded path, not an equal, and `ParsedQuery.parser` records which ran.
"""
from __future__ import annotations

import json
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_parse_rules.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/retriever/parse.py tests/test_parse_rules.py
git commit -m "feat: add rule-based query parser fallback"
```

---

## Task 5: OpenRouter client and LLM query parser

**Files:**
- Create: `fashion_retrieval/llm.py`
- Modify: `fashion_retrieval/retriever/parse.py` (add `parse_query`)
- Test: `tests/test_parse_llm.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_parse_llm.py
import pytest

from fashion_retrieval.retriever.parse import parse_query
from fashion_retrieval.schema import ParsedQuery


class FakeLLM:
    def __init__(self, payload=None, fail=False):
        self.payload, self.fail, self.calls = payload, fail, 0

    def json(self, prompt, schema, model=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("api down")
        return self.payload


def test_uses_llm_result_when_available():
    llm = FakeLLM({"garments": [{"category": "tie", "color": "red"},
                                {"category": "shirt", "color": "white"}],
                   "scene": "office", "formality": 0.9})
    q = parse_query("a red tie and a white shirt in a formal setting", llm=llm)
    assert q.parser == "llm"
    assert {(g.category, g.color) for g in q.garments} == {("tie", "red"), ("shirt", "white")}
    assert q.scene == "office"
    assert q.formality == 0.9


def test_falls_back_to_rules_when_llm_raises():
    llm = FakeLLM(fail=True)
    q = parse_query("a bright yellow raincoat", llm=llm)
    assert q.parser == "rules"
    assert q.garments[0].color == "yellow"


def test_falls_back_when_llm_returns_garbage():
    q = parse_query("a bright yellow raincoat", llm=FakeLLM({"nonsense": True}))
    assert q.parser == "rules"
    assert q.garments[0].category == "raincoat"


def test_falls_back_when_llm_is_none():
    q = parse_query("a blue shirt", llm=None)
    assert q.parser == "rules"


def test_normalises_unknown_color_to_none():
    llm = FakeLLM({"garments": [{"category": "shirt", "color": "chartreuse"}],
                   "scene": None, "formality": None})
    q = parse_query("a chartreuse shirt", llm=llm)
    assert q.garments[0].color is None  # unknown colour must not fabricate a match


def test_clamps_formality_into_range():
    llm = FakeLLM({"garments": [], "scene": None, "formality": 5.0})
    assert parse_query("x", llm=llm).formality == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_parse_llm.py -v`
Expected: FAIL — `ImportError: cannot import name 'parse_query'`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/llm.py
"""The only module that talks to OpenRouter."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

from fashion_retrieval import config


def load_env(path: Path | None = None) -> None:
    """Minimal .env loader; avoids a dependency and handles the BOM Windows adds."""
    p = path or (config.ROOT / ".env")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class OpenRouterLLM:
    """Thin wrapper. `json()` is the only method callers need."""

    def __init__(self, api_key: str | None = None):
        load_env()
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not set (put it in .env)")
        from openai import OpenAI
        self.client = OpenAI(base_url=config.OPENROUTER_BASE_URL, api_key=key)

    def json(self, prompt: str, schema: dict, model: str | None = None,
             image_b64: str | None = None) -> dict:
        content: list | str
        if image_b64:
            content = [{"type": "text", "text": prompt},
                       {"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]
        else:
            content = prompt
        resp = self.client.chat.completions.create(
            model=model or config.PARSER_MODEL,
            messages=[{"role": "user", "content": content}],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "result", "strict": True,
                                             "schema": schema}},
            max_tokens=800,
        )
        return json.loads(resp.choices[0].message.content)


def encode_image(path: str | Path, max_side: int = 512) -> str:
    """Downscale then base64-encode. Full-size images waste tokens and money."""
    import io

    from PIL import Image
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()
```

Append to `fashion_retrieval/retriever/parse.py`:

```python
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

    scene = raw.get("scene")
    scene = str(scene).lower() if scene in _SCENES else None

    formality = raw.get("formality")
    if formality is not None:
        formality = min(1.0, max(0.0, float(formality)))

    return ParsedQuery(raw=query, garments=garments, scene=scene,
                       formality=formality, parser="llm")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_parse_llm.py tests/test_parse_rules.py -v`
Expected: PASS (14 tests)

- [ ] **Step 5: Verify against the live API**

Run:
```bash
./.venv/Scripts/python.exe -c "
from fashion_retrieval.llm import OpenRouterLLM
from fashion_retrieval.retriever.parse import parse_query
for q in ['A red tie and a white shirt in a formal setting',
          'Someone wearing a blue shirt sitting on a park bench']:
    print(q, '->', parse_query(q, llm=OpenRouterLLM()))
"
```
Expected: `parser='llm'`, tie bound to red and shirt to white, scene `office`/`park`.

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/llm.py fashion_retrieval/retriever/parse.py tests/test_parse_llm.py
git commit -m "feat: add OpenRouter client and LLM query parser with rule fallback"
```

---

## Task 6: Corpus from Fashionpedia

**Files:**
- Create: `fashion_retrieval/indexer/fashionpedia.py`
- Test: `tests/test_fashionpedia.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_fashionpedia.py
import json

import pytest

from fashion_retrieval.indexer.fashionpedia import (decode_segmentation,
                                                    load_annotations, gt_regions_for_image)


@pytest.fixture(scope="module")
def ann():
    return load_annotations()


def test_loads_all_annotated_val_images(ann):
    assert len(ann.images) == 1158
    assert len(ann.categories) == 46


def test_category_lookup_returns_names(ann):
    assert ann.categories[0] == "shirt, blouse"
    assert "pants" in ann.categories.values()


def test_no_attribute_is_a_color(ann):
    """Documents WHY colour ground truth must come from a VLM."""
    colors = {"red", "blue", "green", "yellow", "black", "white", "pink", "purple"}
    for name in ann.attributes.values():
        assert not (set(name.lower().split()) & colors), f"unexpected colour attr: {name}"


def test_groups_annotations_by_image(ann):
    img_id = next(iter(ann.by_image))
    assert all(a["image_id"] == img_id for a in ann.by_image[img_id])


def test_decodes_polygon_segmentation_to_mask():
    seg = [[0, 0, 10, 0, 10, 10, 0, 10]]  # a 10x10 square
    mask = decode_segmentation(seg, height=20, width=20)
    assert mask.shape == (20, 20)
    assert mask[5, 5]
    assert not mask[15, 15]
    assert 80 <= mask.sum() <= 121


def test_gt_regions_carry_category_and_mask(ann):
    img = ann.images[0]
    regions = gt_regions_for_image(ann, img["id"])
    assert all(r.category in ann.categories.values() for r in regions)
    assert all(r.mask.shape == (img["height"], img["width"]) for r in regions)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_fashionpedia.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/fashionpedia.py
"""Load Fashionpedia's val split: 1,158 images with GT masks and categories.

Note what is NOT here: colour. None of Fashionpedia's 294 attributes is a
colour (see test_no_attribute_is_a_color), which is why evaluation labels
colours with a VLM instead of reading them off the annotations.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from fashion_retrieval import config


@dataclass
class Annotations:
    images: list[dict]
    categories: dict[int, str]
    attributes: dict[int, str]
    by_image: dict[int, list[dict]]


@dataclass
class GTRegion:
    category: str
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    attribute_ids: list[int]


def load_annotations(path: Path | None = None) -> Annotations:
    data = json.loads((path or config.FASHIONPEDIA_ANN).read_text(encoding="utf-8"))
    by_image: dict[int, list[dict]] = {}
    for a in data["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    return Annotations(
        images=data["images"],
        categories={c["id"]: c["name"] for c in data["categories"]},
        attributes={a["id"]: a["name"] for a in data["attributes"]},
        by_image=by_image,
    )


def decode_segmentation(seg, height: int, width: int) -> np.ndarray:
    """Fashionpedia stores polygons as flat [x1,y1,x2,y2,...] lists."""
    if isinstance(seg, str):
        seg = json.loads(seg)
    img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(img)
    for poly in seg:
        if len(poly) >= 6:
            draw.polygon([(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)], fill=1)
    return np.array(img, dtype=bool)


def gt_regions_for_image(ann: Annotations, image_id: int) -> list[GTRegion]:
    meta = next(i for i in ann.images if i["id"] == image_id)
    out = []
    for a in ann.by_image.get(image_id, []):
        x, y, w, h = (int(v) for v in a["bbox"])
        out.append(GTRegion(
            category=ann.categories[a["category_id"]],
            mask=decode_segmentation(a["segmentation"], meta["height"], meta["width"]),
            bbox=(x, y, w, h),
            attribute_ids=a.get("attribute_ids", []),
        ))
    return out


def extract_images(zip_path: Path | None = None, dest: Path | None = None) -> dict[int, Path]:
    """Extract only the annotated images; the zip also holds 2k unannotated ones."""
    zip_path = zip_path or config.FASHIONPEDIA_ZIP
    dest = dest or (config.IMAGES / "fashionpedia")
    dest.mkdir(parents=True, exist_ok=True)
    ann = load_annotations()
    wanted = {i["file_name"]: i["id"] for i in ann.images}
    out: dict[int, Path] = {}
    with zipfile.ZipFile(zip_path) as z:
        members = {Path(n).name: n for n in z.namelist() if n.lower().endswith(".jpg")}
        for fname, img_id in wanted.items():
            target = dest / fname
            if not target.exists():
                with z.open(members[fname]) as src:
                    target.write_bytes(src.read())
            out[img_id] = target
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_fashionpedia.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Extract the images**

Run:
```bash
./.venv/Scripts/python.exe -c "
from fashion_retrieval.indexer.fashionpedia import extract_images
p = extract_images(); print('extracted', len(p), 'images')
"
```
Expected: `extracted 1158 images`

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/indexer/fashionpedia.py tests/test_fashionpedia.py
git commit -m "feat: load Fashionpedia val split with GT masks and categories"
```

---

## Task 7: Context images from Openverse

**Files:**
- Create: `fashion_retrieval/indexer/openverse.py`
- Test: `tests/test_openverse.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_openverse.py
from fashion_retrieval.indexer.openverse import build_search_url, parse_results


def test_url_requests_only_permissive_licenses():
    url = build_search_url("person in park", page=1, page_size=20)
    assert "license=cc0%2Cby" in url or "license=cc0,by" in url
    assert "q=person+in+park" in url or "q=person%20in%20park" in url


def test_url_paginates():
    assert "page=3" in build_search_url("x", page=3, page_size=20)


def test_parse_keeps_attribution():
    payload = {"results": [{
        "id": "abc", "url": "https://example.com/a.jpg", "title": "A person",
        "license": "by", "license_version": "2.0", "creator": "Jane",
        "foreign_landing_url": "https://example.com/page",
    }]}
    refs = parse_results(payload, bucket="park")
    assert len(refs) == 1
    r = refs[0]
    assert r.image_id == "openverse_abc"
    assert r.bucket == "park"
    assert r.attribution["license"] == "by"
    assert r.attribution["creator"] == "Jane"


def test_parse_skips_results_without_a_url():
    payload = {"results": [{"id": "a", "license": "by"},
                           {"id": "b", "url": "https://x/b.jpg", "license": "cc0"}]}
    assert len(parse_results(payload, bucket="home")) == 1


def test_parse_handles_empty_payload():
    assert parse_results({"results": []}, bucket="office") == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_openverse.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/openverse.py
"""Fetch CC-licensed context images.

Fashionpedia is studio imagery and cannot answer the location queries the
brief grades. Openverse needs no API key and its cc0/by images may be shown
in the write-up -- unlike the Unsplash Lite Dataset, whose terms forbid
disclosing any portion of the data.
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from fashion_retrieval import config

_UA = "glance-fashion-retrieval-research/0.1"


@dataclass
class ImageRef:
    image_id: str
    url: str
    bucket: str
    title: str
    attribution: dict


def build_search_url(query: str, page: int = 1, page_size: int = 20) -> str:
    params = {
        "q": query,
        "license": config.OPENVERSE_LICENSES,
        "page": page,
        "page_size": page_size,
        "mature": "false",
    }
    return config.OPENVERSE_API + "?" + urllib.parse.urlencode(params)


def parse_results(payload: dict, bucket: str) -> list[ImageRef]:
    out = []
    for r in payload.get("results", []):
        url = r.get("url")
        if not url:
            continue
        out.append(ImageRef(
            image_id=f"openverse_{r['id']}",
            url=url,
            bucket=bucket,
            title=r.get("title") or "",
            attribution={
                "license": r.get("license"),
                "license_version": r.get("license_version"),
                "creator": r.get("creator"),
                "source_page": r.get("foreign_landing_url"),
            },
        ))
    return out


def _get(url: str, retries: int = 3) -> dict:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read())
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return {}


def fetch_bucket(bucket: str, queries: list[str], target: int) -> list[ImageRef]:
    seen: dict[str, ImageRef] = {}
    for q in queries:
        page = 1
        while len(seen) < target and page <= 3:
            for ref in parse_results(_get(build_search_url(q, page, 20)), bucket):
                seen.setdefault(ref.image_id, ref)
            page += 1
        if len(seen) >= target:
            break
    return list(seen.values())[:target]


def download(refs: list[ImageRef], dest: Path | None = None) -> dict[str, Path]:
    """Resumable: skips anything already on disk."""
    dest = dest or (config.IMAGES / "openverse")
    dest.mkdir(parents=True, exist_ok=True)
    out: dict[str, Path] = {}
    for ref in refs:
        target = dest / f"{ref.image_id}.jpg"
        if target.exists():
            out[ref.image_id] = target
            continue
        try:
            req = urllib.request.Request(ref.url, headers={"User-Agent": _UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                target.write_bytes(r.read())
            out[ref.image_id] = target
        except Exception:
            continue  # a dead CDN link is not worth failing the run over
    return out


def fetch_all() -> tuple[list[ImageRef], dict[str, Path]]:
    refs: list[ImageRef] = []
    for bucket, queries in config.CONTEXT_QUERIES.items():
        refs.extend(fetch_bucket(bucket, queries, config.CONTEXT_TARGET_PER_BUCKET))
    return refs, download(refs)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_openverse.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Fetch the context images**

Run:
```bash
./.venv/Scripts/python.exe -c "
from fashion_retrieval.indexer.openverse import fetch_all
refs, paths = fetch_all()
print('refs:', len(refs), '| downloaded:', len(paths))
import collections; print(collections.Counter(r.bucket for r in refs))
"
```
Expected: ~200-300 downloaded, spread across office/street/park/home.
If a bucket is thin, add query variants to `config.CONTEXT_QUERIES` and rerun — it's resumable.

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/indexer/openverse.py tests/test_openverse.py
git commit -m "feat: fetch CC-licensed context images from Openverse"
```

---

## Task 8: FashionCLIP embedding

**Files:**
- Create: `fashion_retrieval/indexer/embed.py`
- Test: `tests/test_embed.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_embed.py
import numpy as np
import pytest
from PIL import Image

from fashion_retrieval.indexer.embed import Embedder


@pytest.fixture(scope="module")
def emb():
    return Embedder()


def test_text_embedding_is_unit_normalised(emb):
    v = emb.embed_text(["a red shirt"])
    assert v.shape == (1, 512)
    assert np.linalg.norm(v[0]) == pytest.approx(1.0, abs=1e-4)


def test_image_embedding_shape(emb):
    imgs = [Image.new("RGB", (224, 224), (200, 30, 30))]
    assert emb.embed_images(imgs).shape == (1, 512)


def test_fashion_clip_prefers_the_right_garment(emb):
    """Sanity: the domain model must at least separate obvious garments."""
    red = Image.new("RGB", (224, 224), (200, 30, 30))
    iv = emb.embed_images([red])
    tv = emb.embed_text(["a red shirt", "a blue shirt"])
    sims = iv @ tv.T
    assert sims[0, 0] > sims[0, 1]


def test_batching_matches_single(emb):
    imgs = [Image.new("RGB", (64, 64), c) for c in [(200, 0, 0), (0, 0, 200), (0, 200, 0)]]
    batched = emb.embed_images(imgs, batch_size=2)
    singles = np.vstack([emb.embed_images([i]) for i in imgs])
    assert np.allclose(batched, singles, atol=1e-3)


def test_empty_input_returns_empty_array(emb):
    assert emb.embed_images([]).shape == (0, 512)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_embed.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/embed.py
"""FashionCLIP image/text embedding.

FashionCLIP 2.0 is CLIP ViT-B/32 fine-tuned on ~800k fashion pairs. It
knows garment vocabulary vanilla CLIP fumbles ("peplum", "henley",
"raglan"). It does NOT fix compositionality -- that is score.py's job.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from fashion_retrieval import config


class Embedder:
    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import CLIPModel, CLIPProcessor
        self.model_id = model_id or config.FASHION_CLIP_ID
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(self.model_id)

    @staticmethod
    def _norm(x: torch.Tensor) -> np.ndarray:
        return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def embed_text(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if not texts:
            return np.zeros((0, config.EMBED_DIM), dtype=np.float32)
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.processor(text=texts[i:i + batch_size], return_tensors="pt",
                                   padding=True, truncation=True).to(self.device)
            out.append(self._norm(self.model.get_text_features(**batch)))
        return np.vstack(out)

    @torch.no_grad()
    def embed_images(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        if not images:
            return np.zeros((0, config.EMBED_DIM), dtype=np.float32)
        out = []
        for i in range(0, len(images), batch_size):
            batch = self.processor(images=images[i:i + batch_size],
                                   return_tensors="pt").to(self.device)
            out.append(self._norm(self.model.get_image_features(**batch)))
        return np.vstack(out)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_embed.py -v`
Expected: PASS (5 tests). First run downloads ~605MB.

- [ ] **Step 5: Confirm the GPU is actually used**

Run:
```bash
./.venv/Scripts/python.exe -c "
from fashion_retrieval.indexer.embed import Embedder
e = Embedder(); print('device:', e.device)
import torch; print('cuda:', torch.cuda.is_available())
"
```
Expected: `device: cuda`. If `cpu`, the CUDA torch install failed — fix before indexing.

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/indexer/embed.py tests/test_embed.py
git commit -m "feat: add FashionCLIP embedder"
```

---

## Task 9: Garment segmentation

**Files:**
- Create: `fashion_retrieval/indexer/segment.py`
- Test: `tests/test_segment.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_segment.py
import numpy as np
import pytest
from PIL import Image

from fashion_retrieval.indexer.segment import Segmenter, masks_from_logits


def test_masks_from_logits_splits_classes():
    logits = np.zeros((3, 4, 4))   # 3 classes, 4x4
    logits[0] = 1.0                # class 0 (background) wins everywhere
    logits[1, :2, :] = 5.0         # class 1 wins on the top half
    id2label = {0: "unlabelled", 1: "shirt, blouse", 2: "pants"}
    masks = masks_from_logits(logits, id2label, min_area_frac=0.01)
    assert len(masks) == 1
    assert masks[0][0] == "shirt, blouse"
    assert masks[0][1].sum() == 8


def test_masks_from_logits_drops_background():
    logits = np.zeros((2, 4, 4)); logits[0] = 1.0
    assert masks_from_logits(logits, {0: "unlabelled", 1: "pants"}, 0.01) == []


def test_masks_from_logits_drops_specks():
    logits = np.zeros((2, 10, 10)); logits[0] = 1.0
    logits[1, 0, 0] = 5.0          # 1 pixel of 100 = 1%
    assert masks_from_logits(logits, {0: "unlabelled", 1: "pants"}, 0.05) == []


@pytest.fixture(scope="module")
def seg():
    return Segmenter()


def test_segmenter_returns_masks_at_image_resolution(seg):
    img = Image.new("RGB", (300, 400), (120, 120, 120))
    for _, mask in seg.segment(img):
        assert mask.shape == (400, 300)


def test_segmenter_labels_are_from_the_fashionpedia_space(seg):
    assert "shirt, blouse" in seg.id2label.values()
    assert "pants" in seg.id2label.values()
    assert len(seg.id2label) == 47
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_segment.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/segment.py
"""Garment segmentation with SegFormer-B3.

We run our own segmenter rather than reading Fashionpedia's GT masks:
GT masks don't exist for the Openverse images, and using them at retrieval
time would make evaluation circular. Its 47 classes match Fashionpedia's
label space, so categories line up with the GT used for evaluation.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from fashion_retrieval import config

_BACKGROUND = {"unlabelled", "background"}


def masks_from_logits(logits: np.ndarray, id2label: dict[int, str],
                      min_area_frac: float) -> list[tuple[str, np.ndarray]]:
    """Argmax over classes, then one boolean mask per surviving class."""
    winner = logits.argmax(axis=0)
    total = winner.size
    out = []
    for class_id in np.unique(winner):
        label = id2label.get(int(class_id), "")
        if label.lower() in _BACKGROUND:
            continue
        mask = winner == class_id
        if mask.sum() / total < min_area_frac:
            continue
        out.append((label, mask))
    return out


class Segmenter:
    def __init__(self, model_id: str | None = None, device: str | None = None):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
        self.model_id = model_id or config.SEGFORMER_ID
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(self.model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            self.model_id).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def segment(self, image: Image.Image,
                min_area_frac: float | None = None) -> list[tuple[str, np.ndarray]]:
        image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        # SegFormer emits logits at 1/4 resolution; upsample to the original.
        logits = torch.nn.functional.interpolate(
            logits, size=(image.height, image.width), mode="bilinear", align_corners=False)
        return masks_from_logits(
            logits[0].cpu().numpy(), self.id2label,
            min_area_frac if min_area_frac is not None else config.MIN_REGION_AREA_FRAC)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_segment.py -v`
Expected: PASS (5 tests). First run downloads ~189MB.

- [ ] **Step 5: Eyeball it on a real image**

Run:
```bash
./.venv/Scripts/python.exe -c "
from PIL import Image
from pathlib import Path
from fashion_retrieval import config
from fashion_retrieval.indexer.segment import Segmenter
from fashion_retrieval.indexer.color import name_color
import numpy as np
p = sorted((config.IMAGES/'fashionpedia').glob('*.jpg'))[0]
img = Image.open(p).convert('RGB'); arr = np.array(img)
for label, mask in Segmenter().segment(img):
    print(f'{label:35s} area={mask.mean():.3f} color={name_color(arr, mask)}')
"
```
Expected: plausible garment labels with plausible colors. This is the first end-to-end sight of the core mechanism.

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/indexer/segment.py tests/test_segment.py
git commit -m "feat: add SegFormer garment segmentation"
```

---

## Task 10: Scene and formality

**Files:**
- Create: `fashion_retrieval/indexer/scene.py`
- Test: `tests/test_scene.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scene.py
import numpy as np

from fashion_retrieval.indexer.scene import classify_scene, formality_from_sims


def test_classify_scene_picks_the_argmax():
    sims = np.array([[0.1, 0.9, 0.2, 0.1, 0.0, 0.0]])
    assert classify_scene(sims, ["office", "street", "park", "home", "studio", "runway"]) \
        == ["street"]


def test_classify_scene_handles_a_batch():
    sims = np.array([[0.9, 0.1], [0.1, 0.9]])
    assert classify_scene(sims, ["office", "park"]) == ["office", "park"]


def test_formality_is_a_softmax_over_two_prompts():
    assert formality_from_sims(np.array([[0.9, 0.1]]))[0] > 0.5
    assert formality_from_sims(np.array([[0.1, 0.9]]))[0] < 0.5


def test_formality_is_bounded():
    f = formality_from_sims(np.array([[10.0, -10.0], [-10.0, 10.0]]))
    assert all(0.0 <= x <= 1.0 for x in f)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_scene.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/scene.py
"""Zero-shot scene label and formality score from CLIP similarities.

Zero-shot by construction: no scene classifier is trained, so adding a new
scene means adding a prompt to config.SCENE_LABELS -- nothing else.
"""
from __future__ import annotations

import numpy as np

from fashion_retrieval import config
from fashion_retrieval.indexer.embed import Embedder


def classify_scene(sims: np.ndarray, names: list[str]) -> list[str]:
    return [names[i] for i in sims.argmax(axis=1)]


def formality_from_sims(sims: np.ndarray, temperature: float = 0.07) -> list[float]:
    """sims[:, 0] is the formal prompt, sims[:, 1] the casual one."""
    z = sims / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return (e[:, 0] / e.sum(axis=1)).tolist()


class SceneTagger:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.scene_vecs = embedder.embed_text([f"a photo taken in {p}"
                                               for p in config.SCENE_LABELS])
        self.formality_vecs = embedder.embed_text(
            [f"a person wearing {p}" for p in config.FORMALITY_PROMPTS])

    def tag(self, image_vecs: np.ndarray) -> tuple[list[str], list[float]]:
        if len(image_vecs) == 0:
            return [], []
        scenes = classify_scene(image_vecs @ self.scene_vecs.T, config.SCENE_NAMES)
        formality = formality_from_sims(image_vecs @ self.formality_vecs.T)
        return scenes, formality
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_scene.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/indexer/scene.py tests/test_scene.py
git commit -m "feat: add zero-shot scene and formality tagging"
```

---

## Task 11: VLM captioning

**Files:**
- Create: `fashion_retrieval/indexer/caption.py`
- Test: `tests/test_caption.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_caption.py
import json

from fashion_retrieval.indexer.caption import CaptionCache, caption_image


class FakeLLM:
    def __init__(self, text="a person in a red shirt", fail=False):
        self.text, self.fail, self.calls = text, fail, 0

    def json(self, prompt, schema, model=None, image_b64=None):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        return {"caption": self.text}


def test_caption_returns_text(tmp_path):
    img = tmp_path / "a.jpg"
    _write_jpeg(img)
    assert caption_image(img, FakeLLM()) == "a person in a red shirt"


def test_caption_returns_none_on_failure(tmp_path):
    img = tmp_path / "a.jpg"
    _write_jpeg(img)
    assert caption_image(img, FakeLLM(fail=True)) is None


def test_cache_avoids_a_second_api_call(tmp_path):
    cache = CaptionCache(tmp_path / "c.json")
    llm = FakeLLM()
    img = tmp_path / "a.jpg"
    _write_jpeg(img)
    a = cache.get_or_caption("id1", img, llm)
    b = cache.get_or_caption("id1", img, llm)
    assert a == b
    assert llm.calls == 1  # captioning costs money; never pay twice


def test_cache_persists_across_instances(tmp_path):
    p = tmp_path / "c.json"
    img = tmp_path / "a.jpg"
    _write_jpeg(img)
    CaptionCache(p).get_or_caption("id1", img, FakeLLM())
    llm2 = FakeLLM()
    CaptionCache(p).get_or_caption("id1", img, llm2)
    assert llm2.calls == 0


def _write_jpeg(path):
    from PIL import Image
    Image.new("RGB", (32, 32), (200, 30, 30)).save(path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_caption.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/caption.py
"""VLM captions, cached on disk.

Captions are an auxiliary signal, not the index: whatever a captioner omits
would be permanently unsearchable, which is why retrieval runs on region
embeddings instead. The cache exists because captioning is the only part of
indexing that costs money.
"""
from __future__ import annotations

import json
from pathlib import Path

from fashion_retrieval import config
from fashion_retrieval.llm import encode_image

_SCHEMA = {
    "type": "object",
    "properties": {"caption": {"type": "string"}},
    "required": ["caption"],
    "additionalProperties": False,
}

_PROMPT = ("Describe this photo for a fashion search index in one sentence. "
           "State each visible garment, its colour, and the setting. "
           "Bind each colour to its own garment. Do not speculate beyond what is visible.")


def caption_image(path: Path, llm, model: str | None = None) -> str | None:
    try:
        out = llm.json(_PROMPT, _SCHEMA, model=model or config.CAPTION_MODEL,
                       image_b64=encode_image(path))
        return str(out["caption"]).strip()
    except Exception:
        return None


class CaptionCache:
    def __init__(self, path: Path | None = None):
        self.path = path or (config.CACHE / "captions.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, str] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def get_or_caption(self, image_id: str, path: Path, llm,
                       model: str | None = None) -> str | None:
        if image_id in self.data:
            return self.data[image_id]
        cap = caption_image(path, llm, model)
        if cap is not None:
            self.data[image_id] = cap
            self.flush()
        return cap

    def flush(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_caption.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/indexer/caption.py tests/test_caption.py
git commit -m "feat: add cached VLM captioning"
```

---

## Task 12: Qdrant store

**Files:**
- Create: `fashion_retrieval/indexer/store.py`
- Test: `tests/test_store.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_store.py
import numpy as np
import pytest

from fashion_retrieval.indexer.store import Store
from fashion_retrieval.schema import ImageRecord, Region


def rec(image_id, gvec, regions=(), scene="park", formality=0.2):
    return ImageRecord(image_id=image_id, path=f"/tmp/{image_id}.jpg", source="test",
                       regions=list(regions), scene_embedding=gvec.tolist(),
                       global_embedding=gvec.tolist(), scene_label=scene,
                       formality=formality, caption="a caption")


def unit(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def store(tmp_path):
    return Store(path=tmp_path / "q", recreate=True)


def test_upsert_then_search_returns_the_nearest(store):
    a, b = unit(1), unit(2)
    store.upsert([rec("a", a), rec("b", b)])
    hits = store.search_global(a, limit=1)
    assert hits[0][0] == "a"


def test_search_respects_the_limit(store):
    store.upsert([rec(str(i), unit(i)) for i in range(10)])
    assert len(store.search_global(unit(0), limit=3)) == 3


def test_regions_roundtrip(store):
    r = Region(category="shirt, blouse", color="blue", color_confidence=0.9,
               embedding=[0.0] * 512, bbox=(1, 2, 3, 4), area_frac=0.3)
    store.upsert([rec("a", unit(1), regions=[r])])
    got = store.get_regions(["a"])
    assert got["a"][0].category == "shirt, blouse"
    assert got["a"][0].color == "blue"
    assert got["a"][0].bbox == (1, 2, 3, 4)


def test_get_records_returns_scene_and_formality(store):
    store.upsert([rec("a", unit(1), scene="office", formality=0.9)])
    got = store.get_records(["a"])
    assert got["a"].scene_label == "office"
    assert got["a"].formality == 0.9


def test_get_regions_for_an_image_without_regions(store):
    store.upsert([rec("a", unit(1))])
    assert store.get_regions(["a"]) == {"a": []}


def test_count_reports_indexed_images(store):
    store.upsert([rec(str(i), unit(i)) for i in range(5)])
    assert store.count() == 5


def test_upsert_is_idempotent(store):
    store.upsert([rec("a", unit(1))])
    store.upsert([rec("a", unit(1))])
    assert store.count() == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_store.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/store.py
"""Qdrant local-mode wrapper. The only module that talks to the DB.

Two collections. `images` carries the global vector Stage 1 searches;
`regions` carries one point per garment, fetched by filter in Stage 2.
Local mode means no server -- and swapping to a Qdrant server later is a
URL change, because the client API is identical.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from fashion_retrieval import config
from fashion_retrieval.schema import ImageRecord, Region

IMAGES_COLLECTION = "images"
REGIONS_COLLECTION = "regions"


def _point_id(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


class Store:
    def __init__(self, path: Path | None = None, recreate: bool = False):
        self.client = QdrantClient(path=str(path or config.QDRANT_PATH))
        self._ensure(recreate)

    def _ensure(self, recreate: bool) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if recreate:
            for name in (IMAGES_COLLECTION, REGIONS_COLLECTION):
                if name in existing:
                    self.client.delete_collection(name)
            existing = set()
        vp = models.VectorParams(size=config.EMBED_DIM, distance=models.Distance.COSINE)
        if IMAGES_COLLECTION not in existing:
            self.client.create_collection(
                IMAGES_COLLECTION, vectors_config={"global": vp, "scene": vp})
        if REGIONS_COLLECTION not in existing:
            self.client.create_collection(REGIONS_COLLECTION, vectors_config=vp)

    def upsert(self, records: list[ImageRecord]) -> None:
        if not records:
            return
        self.client.upsert(IMAGES_COLLECTION, points=[
            models.PointStruct(
                id=_point_id(r.image_id),
                vector={"global": r.global_embedding, "scene": r.scene_embedding},
                payload={"image_id": r.image_id, "path": r.path, "source": r.source,
                         "scene_label": r.scene_label, "formality": r.formality,
                         "caption": r.caption, "attribution": r.attribution,
                         "n_regions": len(r.regions)},
            ) for r in records])

        region_points = [
            models.PointStruct(
                id=_point_id(f"{r.image_id}#{i}"),
                vector=reg.embedding,
                payload={"image_id": r.image_id, **{k: v for k, v in reg.to_dict().items()
                                                    if k != "embedding"}},
            )
            for r in records for i, reg in enumerate(r.regions)
        ]
        if region_points:
            self.client.upsert(REGIONS_COLLECTION, points=region_points)

    def search_global(self, vector: np.ndarray, limit: int | None = None
                      ) -> list[tuple[str, float]]:
        hits = self.client.query_points(
            IMAGES_COLLECTION, query=np.asarray(vector).tolist(), using="global",
            limit=limit or config.RECALL_K, with_payload=True).points
        return [(h.payload["image_id"], float(h.score)) for h in hits]

    def get_regions(self, image_ids: list[str]) -> dict[str, list[Region]]:
        out: dict[str, list[Region]] = {i: [] for i in image_ids}
        if not image_ids:
            return out
        points, _ = self.client.scroll(
            REGIONS_COLLECTION,
            scroll_filter=models.Filter(must=[models.FieldCondition(
                key="image_id", match=models.MatchAny(any=image_ids))]),
            limit=10_000, with_payload=True, with_vectors=False)
        for p in points:
            d = dict(p.payload)
            img = d.pop("image_id")
            d["embedding"] = []  # Stage 2 scores on category+colour; vectors aren't needed
            out.setdefault(img, []).append(Region.from_dict(d))
        return out

    def get_records(self, image_ids: list[str]) -> dict[str, ImageRecord]:
        out: dict[str, ImageRecord] = {}
        if not image_ids:
            return out
        points = self.client.retrieve(
            IMAGES_COLLECTION, ids=[_point_id(i) for i in image_ids], with_payload=True)
        for p in points:
            d = p.payload
            out[d["image_id"]] = ImageRecord(
                image_id=d["image_id"], path=d["path"], source=d["source"], regions=[],
                scene_embedding=[], global_embedding=[], scene_label=d.get("scene_label"),
                formality=d.get("formality"), caption=d.get("caption"),
                attribution=d.get("attribution"))
        return out

    def count(self) -> int:
        return self.client.count(IMAGES_COLLECTION).count

    def all_image_ids(self) -> list[str]:
        ids, offset = [], None
        while True:
            pts, offset = self.client.scroll(IMAGES_COLLECTION, limit=1000, offset=offset,
                                             with_payload=True, with_vectors=False)
            ids.extend(p.payload["image_id"] for p in pts)
            if offset is None:
                return ids
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_store.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/indexer/store.py tests/test_store.py
git commit -m "feat: add Qdrant store with named vectors"
```

---

## Task 13: Index build orchestration

**Files:**
- Create: `fashion_retrieval/indexer/corpus.py`, `fashion_retrieval/indexer/build.py`
- Test: `tests/test_corpus.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_corpus.py
import json

from fashion_retrieval.indexer.corpus import CorpusEntry, load_manifest, save_manifest


def test_manifest_roundtrips(tmp_path):
    entries = [
        CorpusEntry(image_id="fp_1", path="a.jpg", source="fashionpedia", attribution=None),
        CorpusEntry(image_id="ov_2", path="b.jpg", source="openverse",
                    attribution={"license": "by", "creator": "Jane"}),
    ]
    p = tmp_path / "m.json"
    save_manifest(entries, p)
    got = load_manifest(p)
    assert got == entries


def test_manifest_preserves_attribution(tmp_path):
    p = tmp_path / "m.json"
    save_manifest([CorpusEntry("ov_1", "b.jpg", "openverse", {"license": "cc0"})], p)
    assert load_manifest(p)[0].attribution["license"] == "cc0"


def test_load_missing_manifest_returns_empty(tmp_path):
    assert load_manifest(tmp_path / "nope.json") == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_corpus.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/indexer/corpus.py
"""One manifest describing every image, whatever its source."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from fashion_retrieval import config


@dataclass(eq=True)
class CorpusEntry:
    image_id: str
    path: str
    source: str
    attribution: dict | None = None


def save_manifest(entries: list[CorpusEntry], path: Path | None = None) -> None:
    p = path or (config.DATA / "corpus.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([asdict(e) for e in entries], indent=1), encoding="utf-8")


def load_manifest(path: Path | None = None) -> list[CorpusEntry]:
    p = path or (config.DATA / "corpus.json")
    if not p.exists():
        return []
    return [CorpusEntry(**d) for d in json.loads(p.read_text(encoding="utf-8"))]


def build_manifest() -> list[CorpusEntry]:
    from fashion_retrieval.indexer.fashionpedia import extract_images
    from fashion_retrieval.indexer.openverse import fetch_all

    entries = [CorpusEntry(image_id=f"fp_{img_id}", path=str(p), source="fashionpedia")
               for img_id, p in extract_images().items()]
    refs, paths = fetch_all()
    by_id = {r.image_id: r for r in refs}
    entries += [CorpusEntry(image_id=iid, path=str(p), source="openverse",
                            attribution=by_id[iid].attribution)
                for iid, p in paths.items()]
    save_manifest(entries)
    return entries
```

```python
# fashion_retrieval/indexer/build.py
"""Run the index passes over the corpus. Resumable: re-running skips finished work."""
from __future__ import annotations

import numpy as np
from PIL import Image
from tqdm import tqdm

from fashion_retrieval import config
from fashion_retrieval.indexer.caption import CaptionCache
from fashion_retrieval.indexer.color import name_color
from fashion_retrieval.indexer.corpus import CorpusEntry, build_manifest, load_manifest
from fashion_retrieval.indexer.embed import Embedder
from fashion_retrieval.indexer.scene import SceneTagger
from fashion_retrieval.indexer.segment import Segmenter
from fashion_retrieval.indexer.store import Store
from fashion_retrieval.schema import ImageRecord, Region


def _crop(image: Image.Image, mask: np.ndarray) -> tuple[Image.Image, tuple[int, int, int, int]]:
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    arr = np.array(image)
    box = arr[y0:y1 + 1, x0:x1 + 1].copy()
    # Zero out non-garment pixels so the embedding sees the garment, not its backdrop.
    box[~mask[y0:y1 + 1, x0:x1 + 1]] = 0
    return Image.fromarray(box), (x0, y0, x1 - x0 + 1, y1 - y0 + 1)


def build_index(limit: int | None = None, use_captions: bool = True,
                recreate: bool = False) -> int:
    entries = load_manifest() or build_manifest()
    if limit:
        entries = entries[:limit]

    embedder = Embedder()
    segmenter = Segmenter()
    tagger = SceneTagger(embedder)
    store = Store(recreate=recreate)

    llm = None
    if use_captions:
        try:
            from fashion_retrieval.llm import OpenRouterLLM
            llm = OpenRouterLLM()
        except Exception as e:
            print(f"captions disabled: {e}")
    cache = CaptionCache() if llm else None

    done = set(store.all_image_ids()) if not recreate else set()
    todo = [e for e in entries if e.image_id not in done]
    print(f"{len(done)} already indexed, {len(todo)} to go")

    batch: list[ImageRecord] = []
    for entry in tqdm(todo, desc="indexing"):
        try:
            record = _index_one(entry, embedder, segmenter, tagger, cache, llm)
        except Exception as e:
            print(f"skip {entry.image_id}: {e}")
            continue
        batch.append(record)
        if len(batch) >= 32:
            store.upsert(batch)
            batch = []
    if batch:
        store.upsert(batch)
    return store.count()


def _index_one(entry: CorpusEntry, embedder, segmenter, tagger, cache, llm) -> ImageRecord:
    image = Image.open(entry.path).convert("RGB")
    arr = np.array(image)

    gvec = embedder.embed_images([image])[0]
    scenes, formality = tagger.tag(gvec[None, :])

    masks = segmenter.segment(image)
    regions: list[Region] = []
    if masks:
        crops, metas = [], []
        for label, mask in masks:
            crop, bbox = _crop(image, mask)
            crops.append(crop)
            metas.append((label, mask, bbox))
        vecs = embedder.embed_images(crops)
        for (label, mask, bbox), vec in zip(metas, vecs):
            color, conf = name_color(arr, mask)
            regions.append(Region(category=label, color=color, color_confidence=conf,
                                  embedding=vec.tolist(), bbox=bbox,
                                  area_frac=float(mask.mean())))

    caption = None
    if cache and llm:
        caption = cache.get_or_caption(entry.image_id, entry.path, llm)

    return ImageRecord(image_id=entry.image_id, path=entry.path, source=entry.source,
                       regions=regions, scene_embedding=gvec.tolist(),
                       global_embedding=gvec.tolist(), scene_label=scenes[0],
                       formality=formality[0], caption=caption,
                       attribution=entry.attribution)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_corpus.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Smoke-test on 20 images**

Run:
```bash
./.venv/Scripts/python.exe -c "
from fashion_retrieval.indexer.build import build_index
print('indexed:', build_index(limit=20, use_captions=False, recreate=True))
"
```
Expected: `indexed: 20`, no exceptions.

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/indexer/corpus.py fashion_retrieval/indexer/build.py tests/test_corpus.py
git commit -m "feat: add resumable index build pipeline"
```

---

## Task 14: Two-stage search

**Files:**
- Create: `fashion_retrieval/retriever/search.py`
- Test: `tests/test_search.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_search.py
import numpy as np
import pytest

from fashion_retrieval.retriever.search import Retriever, final_score
from fashion_retrieval.schema import GarmentSlot, ImageRecord, ParsedQuery, Region


def test_final_score_combines_all_terms():
    q = ParsedQuery(raw="x", garments=[GarmentSlot("shirt", "red")], scene="park",
                    formality=0.1)
    good = final_score(q, recall=0.9, bind=1.0, scene_label="park", formality=0.1)
    bad = final_score(q, recall=0.9, bind=0.0, scene_label="office", formality=0.9)
    assert good > bad


def test_scene_mismatch_lowers_score():
    q = ParsedQuery(raw="x", scene="park")
    hit = final_score(q, 0.5, 0.0, "park", 0.5)
    miss = final_score(q, 0.5, 0.0, "office", 0.5)
    assert hit > miss


def test_unconstrained_query_falls_back_to_recall_order():
    q = ParsedQuery(raw="x")  # no garments, scene or formality
    a = final_score(q, 0.9, 0.0, "park", 0.5)
    b = final_score(q, 0.4, 0.0, "park", 0.5)
    assert a > b


def test_score_is_bounded():
    q = ParsedQuery(raw="x", garments=[GarmentSlot("shirt", "red")], scene="park",
                    formality=0.0)
    s = final_score(q, 1.0, 1.0, "park", 0.0)
    assert 0.0 <= s <= 1.0


class FakeStore:
    def __init__(self, records, regions):
        self._records, self._regions = records, regions

    def search_global(self, vector, limit=None):
        return [(i, 0.9 - 0.01 * n) for n, i in enumerate(list(self._records)[:limit or 100])]

    def get_regions(self, ids):
        return {i: self._regions.get(i, []) for i in ids}

    def get_records(self, ids):
        return {i: self._records[i] for i in ids if i in self._records}


class FakeEmbedder:
    def embed_text(self, texts, batch_size=64):
        return np.ones((len(texts), 512), dtype=np.float32) / np.sqrt(512)


def _rec(image_id, scene, formality):
    return ImageRecord(image_id=image_id, path=f"{image_id}.jpg", source="test", regions=[],
                       scene_embedding=[], global_embedding=[], scene_label=scene,
                       formality=formality, caption=None)


def _reg(cat, color):
    return Region(category=cat, color=color, color_confidence=1.0, embedding=[],
                  bbox=(0, 0, 1, 1), area_frac=0.2)


@pytest.fixture
def retriever():
    records = {"correct": _rec("correct", "park", 0.2), "swapped": _rec("swapped", "park", 0.2)}
    regions = {"correct": [_reg("shirt, blouse", "red"), _reg("pants", "blue")],
               "swapped": [_reg("shirt, blouse", "blue"), _reg("pants", "red")]}
    return Retriever(store=FakeStore(records, regions), embedder=FakeEmbedder(), llm=None)


def test_ranks_the_correct_composition_first(retriever):
    hits = retriever.search("a red shirt and blue pants", top_k=2)
    assert hits[0].image_id == "correct"


def test_returns_at_most_top_k(retriever):
    assert len(retriever.search("a red shirt", top_k=1)) == 1


def test_results_carry_an_explanation(retriever):
    hit = retriever.search("a red shirt and blue pants", top_k=1)[0]
    assert hit.parsed.garments
    assert 0.0 <= hit.score <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_search.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/retriever/search.py
"""Two-stage retrieval.

Stage 1 is an ANN lookup over the whole corpus -- sublinear, and the only
stage whose cost grows with corpus size. Stage 2 reranks a fixed RECALL_K
candidates, so its cost is constant whether the corpus holds 1k images or
1M. That split is what makes the compositional scoring affordable.
"""
from __future__ import annotations

from dataclasses import dataclass

from fashion_retrieval import config
from fashion_retrieval.retriever.parse import parse_query
from fashion_retrieval.retriever.score import bind_score
from fashion_retrieval.schema import ImageRecord, ParsedQuery


@dataclass
class Hit:
    image_id: str
    path: str
    score: float
    recall_score: float
    bind_score: float
    scene_label: str | None
    parsed: ParsedQuery
    caption: str | None = None
    attribution: dict | None = None


def final_score(q: ParsedQuery, recall: float, bind: float,
                scene_label: str | None, formality: float | None) -> float:
    """Weighted blend. Terms the query doesn't constrain are dropped and the
    remaining weights renormalised, so an unconstrained query degrades
    cleanly to pure recall order rather than being scored against nothing."""
    terms = [(config.W_RECALL, max(0.0, min(1.0, recall)))]
    if q.garments:
        terms.append((config.W_BINDING, bind))
    if q.scene is not None:
        terms.append((config.W_SCENE, 1.0 if scene_label == q.scene else 0.0))
    if q.formality is not None and formality is not None:
        terms.append((config.W_FORMALITY, 1.0 - abs(q.formality - formality)))
    total_w = sum(w for w, _ in terms)
    return float(sum(w * v for w, v in terms) / total_w)


class Retriever:
    def __init__(self, store=None, embedder=None, llm=None):
        if store is None:
            from fashion_retrieval.indexer.store import Store
            store = Store()
        if embedder is None:
            from fashion_retrieval.indexer.embed import Embedder
            embedder = Embedder()
        self.store, self.embedder, self.llm = store, embedder, llm

    def search(self, query: str, top_k: int | None = None,
               recall_k: int | None = None) -> list[Hit]:
        top_k = top_k or config.DEFAULT_TOP_K
        parsed = parse_query(query, llm=self.llm)

        # Stage 1: dense recall over the whole corpus.
        qvec = self.embedder.embed_text([query])[0]
        candidates = self.store.search_global(qvec, limit=recall_k or config.RECALL_K)
        if not candidates:
            return []

        # Stage 2: compositional rerank of a bounded candidate set.
        ids = [i for i, _ in candidates]
        regions = self.store.get_regions(ids)
        records = self.store.get_records(ids)

        hits = []
        for image_id, recall in candidates:
            rec: ImageRecord | None = records.get(image_id)
            bind = bind_score(parsed.garments, regions.get(image_id, []))
            score = final_score(parsed, recall, bind,
                                rec.scene_label if rec else None,
                                rec.formality if rec else None)
            hits.append(Hit(image_id=image_id, path=rec.path if rec else "", score=score,
                            recall_score=recall, bind_score=bind,
                            scene_label=rec.scene_label if rec else None, parsed=parsed,
                            caption=rec.caption if rec else None,
                            attribution=rec.attribution if rec else None))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_search.py -v`
Expected: PASS (7 tests). The first test is the thesis: correct composition ranks above the swap.

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/retriever/search.py tests/test_search.py
git commit -m "feat: add two-stage retrieval with compositional rerank"
```

---

## Task 15: CLI

**Files:**
- Create: `fashion_retrieval/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli.py
from fashion_retrieval.cli import build_parser


def test_index_command_parses():
    a = build_parser().parse_args(["index", "--limit", "50", "--no-captions"])
    assert a.command == "index"
    assert a.limit == 50
    assert a.no_captions


def test_search_command_parses():
    a = build_parser().parse_args(["search", "a red shirt", "-k", "3"])
    assert a.command == "search"
    assert a.query == "a red shirt"
    assert a.k == 3


def test_search_defaults_to_five():
    assert build_parser().parse_args(["search", "x"]).k == 5


def test_evaluate_command_parses():
    assert build_parser().parse_args(["evaluate"]).command == "evaluate"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/cli.py
"""Entry points: index, search, evaluate."""
from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fashion-retrieval",
                                description="Multimodal fashion & context retrieval")
    sub = p.add_subparsers(dest="command", required=True)

    idx = sub.add_parser("index", help="build the search index")
    idx.add_argument("--limit", type=int, default=None, help="index only the first N images")
    idx.add_argument("--no-captions", action="store_true", help="skip VLM captioning")
    idx.add_argument("--recreate", action="store_true", help="wipe and rebuild")

    s = sub.add_parser("search", help="search the index")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5, help="results to return")
    s.add_argument("--no-llm", action="store_true", help="use the rule-based parser")
    s.add_argument("--explain", action="store_true", help="show score breakdown")

    ev = sub.add_parser("evaluate", help="run the benchmark")
    ev.add_argument("--figures", action="store_true", help="also write result grids")
    return p


def _llm_or_none(disabled: bool):
    if disabled:
        return None
    try:
        from fashion_retrieval.llm import OpenRouterLLM
        return OpenRouterLLM()
    except Exception as e:
        print(f"note: LLM parser unavailable ({e}); using rules", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "index":
        from fashion_retrieval.indexer.build import build_index
        n = build_index(limit=args.limit, use_captions=not args.no_captions,
                        recreate=args.recreate)
        print(f"indexed {n} images")
        return 0

    if args.command == "search":
        from fashion_retrieval.retriever.search import Retriever
        hits = Retriever(llm=_llm_or_none(args.no_llm)).search(args.query, top_k=args.k)
        if not hits:
            print("no results (is the index built?)")
            return 1
        print(f'\nQuery: "{args.query}"')
        print(f"Parsed by {hits[0].parsed.parser}: "
              f"garments={[(g.category, g.color) for g in hits[0].parsed.garments]} "
              f"scene={hits[0].parsed.scene} formality={hits[0].parsed.formality}\n")
        for rank, h in enumerate(hits, 1):
            print(f"{rank}. {h.score:.3f}  {h.path}")
            if args.explain:
                print(f"     recall={h.recall_score:.3f} bind={h.bind_score:.3f} "
                      f"scene={h.scene_label}")
                if h.caption:
                    print(f"     {h.caption}")
        return 0

    if args.command == "evaluate":
        from fashion_retrieval.evaluation.benchmark import run_benchmark
        run_benchmark(write_figures=args.figures)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_cli.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/cli.py tests/test_cli.py
git commit -m "feat: add CLI for index, search, evaluate"
```

---

## Task 16: Build the full index

Not a code task — a run. Do it before the evaluation tasks, which need a populated index.

- [ ] **Step 1: Build the corpus manifest**

Run:
```bash
./.venv/Scripts/python.exe -c "
from fashion_retrieval.indexer.corpus import build_manifest
e = build_manifest()
import collections; print(len(e), collections.Counter(x.source for x in e))
"
```
Expected: ~1,350-1,450 entries; `fashionpedia: 1158`, `openverse: ~200-300`.

- [ ] **Step 2: Index everything**

Run: `./.venv/Scripts/python.exe -m fashion_retrieval.cli index --recreate`
Expected: a progress bar, then `indexed ~1400 images`. Minutes on GPU. Resumable — rerun without `--recreate` if interrupted.

- [ ] **Step 3: Sanity-check the index**

Run:
```bash
./.venv/Scripts/python.exe -c "
from fashion_retrieval.indexer.store import Store
import collections
s = Store()
ids = s.all_image_ids()
print('images:', len(ids))
regs = s.get_regions(ids[:200])
n = [len(v) for v in regs.values()]
print('mean regions/image:', sum(n)/len(n), '| images with 0 regions:', sum(1 for x in n if x==0))
cats = collections.Counter(r.category for v in regs.values() for r in v)
cols = collections.Counter(r.color for v in regs.values() for r in v)
print('top categories:', cats.most_common(8))
print('top colors:', cols.most_common(8))
"
```
Expected: mean regions/image ≥ 1.5; a spread of categories and colors. If most images have 0 regions, segmentation is broken — stop and fix before evaluating.

- [ ] **Step 4: Run the five graded queries**

Run:
```bash
for q in "A person in a bright yellow raincoat" \
         "Professional business attire inside a modern office" \
         "Someone wearing a blue shirt sitting on a park bench" \
         "Casual weekend outfit for a city walk" \
         "A red tie and a white shirt in a formal setting"; do
  ./.venv/Scripts/python.exe -m fashion_retrieval.cli search "$q" -k 5 --explain
done
```
Expected: sensible parses and plausible results. Record anything that looks wrong — it feeds the write-up's limitations section.

- [ ] **Step 5: Commit the manifest**

```bash
git add data/corpus.json
git commit -m "chore: add corpus manifest"
```

---

## Task 17: VLM color ground truth

**Files:**
- Create: `fashion_retrieval/evaluation/__init__.py`, `fashion_retrieval/evaluation/label_colors.py`
- Test: `tests/test_label_colors.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_label_colors.py
from fashion_retrieval.evaluation.label_colors import ColorLabelCache, label_crop


class FakeLLM:
    def __init__(self, color="red"):
        self.color, self.calls = color, 0

    def json(self, prompt, schema, model=None, image_b64=None):
        self.calls += 1
        return {"color": self.color}


def _jpeg(path):
    from PIL import Image
    Image.new("RGB", (32, 32), (200, 30, 30)).save(path)
    return path


def test_label_crop_returns_a_known_color(tmp_path):
    assert label_crop(_jpeg(tmp_path / "a.jpg"), FakeLLM("red")) == "red"


def test_unknown_color_is_rejected(tmp_path):
    assert label_crop(_jpeg(tmp_path / "a.jpg"), FakeLLM("chartreuse")) is None


def test_multicolored_maps_to_none(tmp_path):
    assert label_crop(_jpeg(tmp_path / "a.jpg"), FakeLLM("multicolored")) is None


def test_cache_prevents_a_second_call(tmp_path):
    cache = ColorLabelCache(tmp_path / "c.json")
    llm = FakeLLM()
    img = _jpeg(tmp_path / "a.jpg")
    cache.get_or_label("k1", img, llm)
    cache.get_or_label("k1", img, llm)
    assert llm.calls == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_label_colors.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/evaluation/__init__.py
```

```python
# fashion_retrieval/evaluation/label_colors.py
"""Colour ground truth via a VLM over Fashionpedia's GT-mask crops.

Fashionpedia annotates 294 attributes and not one of them is a colour, so
colour ground truth has to come from somewhere else. Using a VLM over
GROUND-TRUTH masks keeps the labels independent of the retrieval path,
which derives colour from LAB clustering over PREDICTED masks: different
masks, different mechanism, so this is not grading the extractor against
itself.

The labeller is itself a model and can be wrong. validate_labeller()
measures it against a hand-checked sample; the write-up must report that
number rather than treating VLM output as truth.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from fashion_retrieval import config
from fashion_retrieval.indexer.color import COLOR_ANCHORS
from fashion_retrieval.llm import encode_image

_VALID = set(COLOR_ANCHORS)

_SCHEMA = {
    "type": "object",
    "properties": {"color": {"type": "string"}},
    "required": ["color"],
    "additionalProperties": False,
}

_PROMPT = ("This image shows one garment cut out on a black background. "
           "Name its single dominant colour using exactly one of: "
           f"{', '.join(sorted(_VALID))}. "
           "If it is patterned or genuinely multi-coloured with no dominant colour, "
           "answer 'multicolored'. Judge only the garment, never the black background.")


def label_crop(path: Path, llm, model: str | None = None) -> str | None:
    try:
        out = llm.json(_PROMPT, _SCHEMA, model=model or config.CAPTION_MODEL,
                       image_b64=encode_image(path, max_side=256))
        color = str(out["color"]).strip().lower()
        return color if color in _VALID else None
    except Exception:
        return None


class ColorLabelCache:
    def __init__(self, path: Path | None = None):
        self.path = path or (config.CACHE / "color_labels.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, str | None] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def get_or_label(self, key: str, path: Path, llm, model: str | None = None) -> str | None:
        if key in self.data:
            return self.data[key]
        self.data[key] = label_crop(path, llm, model)
        self.flush()
        return self.data[key]

    def flush(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")


def crop_gt_region(image: Image.Image, mask: np.ndarray) -> Image.Image:
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    arr = np.array(image.convert("RGB"))
    box = arr[y0:y1 + 1, x0:x1 + 1].copy()
    box[~mask[y0:y1 + 1, x0:x1 + 1]] = 0
    return Image.fromarray(box)


def label_corpus(min_area_frac: float = 0.02, limit: int | None = None) -> dict:
    """Label every sufficiently large GT garment region. Cached and resumable."""
    from fashion_retrieval.indexer.fashionpedia import (extract_images, gt_regions_for_image,
                                                        load_annotations)
    from fashion_retrieval.llm import OpenRouterLLM

    ann = load_annotations()
    paths = extract_images()
    llm = OpenRouterLLM()
    cache = ColorLabelCache()
    tmp = config.CACHE / "gt_crops"
    tmp.mkdir(parents=True, exist_ok=True)

    from tqdm import tqdm
    images = ann.images[:limit] if limit else ann.images
    labels: dict[str, list[dict]] = {}
    for meta in tqdm(images, desc="labelling colours"):
        img_id = meta["id"]
        if img_id not in paths:
            continue
        image = Image.open(paths[img_id]).convert("RGB")
        out = []
        for i, region in enumerate(gt_regions_for_image(ann, img_id)):
            if region.mask.mean() < min_area_frac:
                continue
            key = f"{img_id}#{i}"
            crop_path = tmp / f"{key.replace('#', '_')}.jpg"
            if not crop_path.exists():
                crop_gt_region(image, region.mask).save(crop_path, quality=85)
            color = cache.get_or_label(key, crop_path, llm)
            if color:
                out.append({"category": region.category, "color": color,
                            "area_frac": float(region.mask.mean())})
        if out:
            labels[f"fp_{img_id}"] = out

    dest = config.CACHE / "color_ground_truth.json"
    dest.write_text(json.dumps(labels, indent=1), encoding="utf-8")
    return labels


def validate_labeller(sample: int = 100, seed: int = 0) -> Path:
    """Emit a hand-verification worksheet. Someone must actually fill this in --
    an unvalidated labeller makes every downstream metric unfalsifiable."""
    labels = json.loads((config.CACHE / "color_ground_truth.json").read_text(encoding="utf-8"))
    flat = [{"key": f"{img}#{i}", "image_id": img, **r}
            for img, regs in labels.items() for i, r in enumerate(regs)]
    rng = np.random.default_rng(seed)
    picked = [flat[i] for i in rng.choice(len(flat), min(sample, len(flat)), replace=False)]
    for p in picked:
        p["crop"] = str(config.CACHE / "gt_crops" /
                        f"{p['key'].replace('fp_', '').replace('#', '_')}.jpg")
        p["human_verdict"] = ""  # fill with "y" or the correct colour
    dest = config.OUTPUTS / "labeller_validation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(picked, indent=1), encoding="utf-8")
    return dest
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_label_colors.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Label the corpus**

Run:
```bash
./.venv/Scripts/python.exe -c "
from fashion_retrieval.evaluation.label_colors import label_corpus
l = label_corpus()
import collections
print('images labelled:', len(l))
print(collections.Counter(r['color'] for v in l.values() for r in v).most_common(10))
"
```
Expected: ~1,000+ images with color labels. Takes several minutes and roughly $1 of API spend. Cached — safe to rerun.

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/evaluation/ tests/test_label_colors.py
git commit -m "feat: add VLM colour ground truth with labeller validation"
```

---

## Task 18: Metrics

**Files:**
- Create: `fashion_retrieval/evaluation/metrics.py`
- Test: `tests/test_metrics.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_metrics.py
import pytest

from fashion_retrieval.evaluation.metrics import mrr, precision_at_k, recall_at_k


def test_precision_at_k_counts_relevant_in_the_top_k():
    assert precision_at_k(["a", "b", "c", "d"], {"a", "c"}, k=4) == 0.5


def test_precision_at_k_truncates_to_k():
    assert precision_at_k(["a", "b", "c"], {"a"}, k=1) == 1.0
    assert precision_at_k(["b", "a"], {"a"}, k=1) == 0.0


def test_precision_with_no_relevant_items_is_zero():
    assert precision_at_k(["a", "b"], set(), k=2) == 0.0


def test_precision_with_fewer_results_than_k_divides_by_k():
    """Returning 1 correct result out of a possible 5 is not perfect precision."""
    assert precision_at_k(["a"], {"a"}, k=5) == pytest.approx(0.2)


def test_mrr_uses_the_first_relevant_rank():
    assert mrr(["x", "a", "y"], {"a"}) == pytest.approx(0.5)
    assert mrr(["a"], {"a"}) == 1.0


def test_mrr_is_zero_when_nothing_relevant_is_returned():
    assert mrr(["x", "y"], {"a"}) == 0.0


def test_recall_at_k():
    assert recall_at_k(["a", "b"], {"a", "c"}, k=2) == 0.5


def test_recall_with_empty_ground_truth_is_zero():
    assert recall_at_k(["a"], set(), k=1) == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_metrics.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/evaluation/metrics.py
"""Standard retrieval metrics. Pure functions over ranked ID lists."""
from __future__ import annotations


def precision_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    """Divides by k, not by len(ranked): returning fewer results than asked
    for is not a way to score perfect precision."""
    if k <= 0:
        return 0.0
    return sum(1 for r in ranked[:k] if r in relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for r in ranked[:k] if r in relevant) / len(relevant)


def mrr(ranked: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_metrics.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/evaluation/metrics.py tests/test_metrics.py
git commit -m "feat: add retrieval metrics"
```

---

## Task 19: Ground truth and the compositional test set

**Files:**
- Create: `fashion_retrieval/evaluation/ground_truth.py`
- Test: `tests/test_ground_truth.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_ground_truth.py
from fashion_retrieval.evaluation.ground_truth import (build_attribute_queries,
                                                       build_compositional_pairs, simple_name)


def test_simple_name_takes_the_first_synonym():
    assert simple_name("shirt, blouse") == "shirt"
    assert simple_name("top, t-shirt, sweatshirt") == "top"
    assert simple_name("pants") == "pants"


def test_attribute_query_groups_images_by_color_and_garment():
    labels = {
        "img1": [{"category": "shirt, blouse", "color": "blue", "area_frac": 0.3}],
        "img2": [{"category": "shirt, blouse", "color": "blue", "area_frac": 0.3}],
        "img3": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3}],
    }
    qs = build_attribute_queries(labels, min_support=2)
    blue = next(q for q in qs if q.text == "a blue shirt")
    assert blue.relevant == {"img1", "img2"}


def test_attribute_queries_respect_min_support():
    labels = {"img1": [{"category": "pants", "color": "olive", "area_frac": 0.3}]}
    assert build_attribute_queries(labels, min_support=2) == []


def test_compositional_pair_needs_two_distinct_colors():
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3},
                       {"category": "pants", "color": "blue", "area_frac": 0.3}]}
    pairs = build_compositional_pairs(labels)
    assert len(pairs) == 1
    p = pairs[0]
    assert p.correct_query == "a red shirt and blue pants"
    assert p.swapped_query == "a blue shirt and red pants"
    assert p.image_id == "img1"


def test_no_pair_when_both_garments_share_a_color():
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3},
                       {"category": "pants", "color": "red", "area_frac": 0.3}]}
    assert build_compositional_pairs(labels) == []


def test_no_pair_from_a_single_garment():
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3}]}
    assert build_compositional_pairs(labels) == []


def test_pairs_skip_tiny_regions():
    labels = {"img1": [{"category": "shirt, blouse", "color": "red", "area_frac": 0.3},
                       {"category": "pants", "color": "blue", "area_frac": 0.001}]}
    assert build_compositional_pairs(labels, min_area_frac=0.02) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_ground_truth.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/evaluation/ground_truth.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_ground_truth.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/evaluation/ground_truth.py tests/test_ground_truth.py
git commit -m "feat: build attribute queries and compositional test pairs"
```

---

## Task 20: Baselines

**Files:**
- Create: `fashion_retrieval/evaluation/baselines.py`
- Test: `tests/test_baselines.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_baselines.py
import numpy as np

from fashion_retrieval.evaluation.baselines import DenseRetriever


class FakeStore:
    def search_global(self, vector, limit=None):
        return [("a", 0.9), ("b", 0.8), ("c", 0.7)][:limit or 3]


class FakeEmbedder:
    def embed_text(self, texts, batch_size=64):
        return np.ones((len(texts), 512), dtype=np.float32) / np.sqrt(512)


def test_dense_retriever_returns_ranked_ids():
    r = DenseRetriever(store=FakeStore(), embedder=FakeEmbedder(), name="fashionclip")
    assert r.rank("a red shirt", k=2) == ["a", "b"]


def test_dense_retriever_reports_its_name():
    assert DenseRetriever(FakeStore(), FakeEmbedder(), name="clip").name == "clip"


def test_dense_retriever_respects_k():
    r = DenseRetriever(FakeStore(), FakeEmbedder(), name="x")
    assert len(r.rank("q", k=1)) == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_baselines.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/evaluation/baselines.py
"""Baselines to beat.

1. Vanilla CLIP -- what the brief warns against.
2. FashionCLIP alone -- domain adaptation without compositional handling.

The gap between (2) and the full pipeline isolates the contribution: same
encoder, same corpus, the only difference is Stage 2 binding.
"""
from __future__ import annotations

import numpy as np

from fashion_retrieval import config


class DenseRetriever:
    """Single-stage: embed the query, return nearest neighbours. No reranking."""

    def __init__(self, store, embedder, name: str):
        self.store, self.embedder, self.name = store, embedder, name

    def rank(self, query: str, k: int = 10) -> list[str]:
        qvec = self.embedder.embed_text([query])[0]
        return [i for i, _ in self.store.search_global(qvec, limit=k)]


class VanillaClipRetriever:
    """Vanilla CLIP needs its own image vectors, so it holds its own index.

    Built in memory rather than in Qdrant: it exists only for the benchmark,
    and keeping it out of the store avoids polluting the real index.
    """

    name = "vanilla_clip"

    def __init__(self, paths: dict[str, str], batch_size: int = 32):
        from PIL import Image

        from fashion_retrieval.indexer.embed import Embedder
        self.embedder = Embedder(model_id=config.VANILLA_CLIP_ID)
        self.image_ids = list(paths)
        vecs = []
        from tqdm import tqdm
        for i in tqdm(range(0, len(self.image_ids), batch_size), desc="vanilla clip index"):
            imgs = [Image.open(paths[j]).convert("RGB")
                    for j in self.image_ids[i:i + batch_size]]
            vecs.append(self.embedder.embed_images(imgs, batch_size=batch_size))
        self.matrix = np.vstack(vecs)

    def rank(self, query: str, k: int = 10) -> list[str]:
        q = self.embedder.embed_text([query])[0]
        order = np.argsort(-(self.matrix @ q))[:k]
        return [self.image_ids[i] for i in order]


class PipelineRetriever:
    """Adapter so the full two-stage system has the same interface as the baselines."""

    name = "full_pipeline"

    def __init__(self, retriever):
        self.retriever = retriever

    def rank(self, query: str, k: int = 10) -> list[str]:
        return [h.image_id for h in self.retriever.search(query, top_k=k)]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_baselines.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add fashion_retrieval/evaluation/baselines.py tests/test_baselines.py
git commit -m "feat: add vanilla CLIP and FashionCLIP baselines"
```

---

## Task 21: Benchmark

**Files:**
- Create: `fashion_retrieval/evaluation/benchmark.py`
- Test: `tests/test_benchmark.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_benchmark.py
from fashion_retrieval.evaluation.benchmark import (compositional_accuracy,
                                                    evaluate_system)
from fashion_retrieval.evaluation.ground_truth import CompositionalPair, Query


class FakeRetriever:
    name = "fake"

    def __init__(self, ranking):
        self.ranking = ranking

    def rank(self, query, k=10):
        return self.ranking.get(query, [])[:k]


def test_evaluate_system_reports_p_at_k_and_mrr():
    queries = [Query(text="a blue shirt", relevant={"img1"}, kind="attribute")]
    r = FakeRetriever({"a blue shirt": ["img1", "img2", "img3", "img4", "img5"]})
    res = evaluate_system(r, queries)
    assert res["p@5"] == 0.2   # 1 relevant of 5 slots
    assert res["mrr"] == 1.0
    assert res["n_queries"] == 1


def test_evaluate_system_averages_over_queries():
    queries = [Query("q1", {"a"}, "attribute"), Query("q2", {"b"}, "attribute")]
    r = FakeRetriever({"q1": ["a"], "q2": ["z"]})
    assert evaluate_system(r, queries)["mrr"] == 0.5


def test_compositional_accuracy_rewards_ranking_correct_above_swap():
    pairs = [CompositionalPair("img1", "a red shirt and blue pants",
                               "a blue shirt and red pants", ("shirt", "red"),
                               ("pants", "blue"))]
    good = FakeRetriever({"a red shirt and blue pants": ["img1"],
                          "a blue shirt and red pants": ["other"]})
    assert compositional_accuracy(good, pairs)["accuracy"] == 1.0


def test_compositional_accuracy_punishes_indifference():
    """A model that returns the same image for both phrasings has not bound anything."""
    pairs = [CompositionalPair("img1", "a red shirt and blue pants",
                               "a blue shirt and red pants", ("shirt", "red"),
                               ("pants", "blue"))]
    blind = FakeRetriever({"a red shirt and blue pants": ["img1"],
                           "a blue shirt and red pants": ["img1"]})
    assert blind.rank("a red shirt and blue pants")[0] == "img1"
    assert compositional_accuracy(blind, pairs)["accuracy"] == 0.0


def test_compositional_accuracy_with_no_pairs():
    assert compositional_accuracy(FakeRetriever({}), [])["accuracy"] == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_benchmark.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/evaluation/benchmark.py
"""Run every system over every query family and emit the results table."""
from __future__ import annotations

import json

from fashion_retrieval import config
from fashion_retrieval.evaluation.ground_truth import (CompositionalPair, Query,
                                                       build_attribute_queries,
                                                       build_compositional_pairs, load_labels)
from fashion_retrieval.evaluation.metrics import mrr, precision_at_k

EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]


def evaluate_system(retriever, queries: list[Query]) -> dict:
    if not queries:
        return {"system": retriever.name, "n_queries": 0, "p@5": 0.0, "p@10": 0.0, "mrr": 0.0}
    p5 = p10 = rr = 0.0
    for q in queries:
        ranked = retriever.rank(q.text, k=10)
        p5 += precision_at_k(ranked, q.relevant, 5)
        p10 += precision_at_k(ranked, q.relevant, 10)
        rr += mrr(ranked, q.relevant)
    n = len(queries)
    return {"system": retriever.name, "n_queries": n, "p@5": p5 / n, "p@10": p10 / n,
            "mrr": rr / n}


def compositional_accuracy(retriever, pairs: list[CompositionalPair], k: int = 5) -> dict:
    """Fraction of pairs where the image ranks in the correct query's top-k but
    NOT in the swapped query's top-k.

    Both conditions matter. Returning the image for the correct phrasing is
    easy; excluding it from the swap is what proves colour was bound to a
    garment rather than to the sentence.
    """
    if not pairs:
        return {"system": retriever.name, "n_pairs": 0, "accuracy": 0.0,
                "correct_hit_rate": 0.0, "swap_reject_rate": 0.0}
    both = hits = rejects = 0
    for p in pairs:
        in_correct = p.image_id in retriever.rank(p.correct_query, k=k)
        in_swapped = p.image_id in retriever.rank(p.swapped_query, k=k)
        hits += in_correct
        rejects += not in_swapped
        both += in_correct and not in_swapped
    n = len(pairs)
    return {"system": retriever.name, "n_pairs": n, "accuracy": both / n,
            "correct_hit_rate": hits / n, "swap_reject_rate": rejects / n}


def run_benchmark(write_figures: bool = False) -> dict:
    from fashion_retrieval.evaluation.baselines import (DenseRetriever, PipelineRetriever,
                                                        VanillaClipRetriever)
    from fashion_retrieval.indexer.embed import Embedder
    from fashion_retrieval.indexer.store import Store
    from fashion_retrieval.retriever.search import Retriever

    labels = load_labels()
    if not labels:
        raise RuntimeError("no colour ground truth; run evaluation.label_colors.label_corpus()")

    attribute_queries = build_attribute_queries(labels)
    pairs = build_compositional_pairs(labels)
    print(f"{len(attribute_queries)} attribute queries | {len(pairs)} compositional pairs")

    store = Store()
    embedder = Embedder()
    llm = None
    try:
        from fashion_retrieval.llm import OpenRouterLLM
        llm = OpenRouterLLM()
    except Exception as e:
        print(f"note: LLM parser unavailable ({e}); pipeline will use rules")

    fashionclip = DenseRetriever(store, embedder, name="fashionclip_only")
    pipeline = PipelineRetriever(Retriever(store=store, embedder=embedder, llm=llm))

    records = store.get_records(store.all_image_ids())
    vanilla = VanillaClipRetriever({i: r.path for i, r in records.items()})

    systems = [vanilla, fashionclip, pipeline]
    results = {
        "attribute": [evaluate_system(s, attribute_queries) for s in systems],
        "compositional": [compositional_accuracy(s, pairs) for s in systems],
        "eval_queries": {},
    }

    for q in EVAL_QUERIES:
        results["eval_queries"][q] = {s.name: s.rank(q, k=5) for s in systems}

    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (config.OUTPUTS / "benchmark.json").write_text(json.dumps(results, indent=1),
                                                   encoding="utf-8")
    _print_table(results)

    if write_figures:
        from fashion_retrieval.evaluation.figures import write_all
        write_all(results, records)
    return results


def _print_table(results: dict) -> None:
    print("\n=== Attribute queries ===")
    print(f"{'system':<20} {'P@5':>8} {'P@10':>8} {'MRR':>8}")
    for r in results["attribute"]:
        print(f"{r['system']:<20} {r['p@5']:>8.3f} {r['p@10']:>8.3f} {r['mrr']:>8.3f}")
    print("\n=== Compositional (correct ranked in, swap ranked out) ===")
    print(f"{'system':<20} {'acc':>8} {'hit':>8} {'reject':>8}")
    for r in results["compositional"]:
        print(f"{r['system']:<20} {r['accuracy']:>8.3f} {r['correct_hit_rate']:>8.3f} "
              f"{r['swap_reject_rate']:>8.3f}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_benchmark.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Run the real benchmark**

Run: `./.venv/Scripts/python.exe -m fashion_retrieval.cli evaluate`
Expected: two tables. The full pipeline should lead on compositional accuracy by a wide margin.

**If the pipeline does NOT beat the baselines, do not tune weights until it does.** Find out why first — the honest result and its diagnosis are worth more than a tuned number, and the write-up has a limitations section for exactly this.

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/evaluation/benchmark.py tests/test_benchmark.py outputs/benchmark.json
git commit -m "feat: add benchmark across vanilla CLIP, FashionCLIP and the full pipeline"
```

---

## Task 22: Figures

**Files:**
- Create: `fashion_retrieval/evaluation/figures.py`
- Test: `tests/test_figures.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_figures.py
from fashion_retrieval.evaluation.figures import comparison_chart, result_grid


def _img(path, color=(200, 30, 30)):
    from PIL import Image
    Image.new("RGB", (64, 64), color).save(path)
    return str(path)


def test_result_grid_writes_a_file(tmp_path):
    paths = [_img(tmp_path / f"{i}.jpg") for i in range(3)]
    out = result_grid("a red shirt", paths, tmp_path / "grid.png")
    assert out.exists()


def test_result_grid_handles_fewer_images_than_slots(tmp_path):
    out = result_grid("q", [_img(tmp_path / "a.jpg")], tmp_path / "g.png", cols=5)
    assert out.exists()


def test_result_grid_with_no_images_still_writes(tmp_path):
    assert result_grid("q", [], tmp_path / "g.png").exists()


def test_comparison_chart_writes_a_file(tmp_path):
    results = {"compositional": [
        {"system": "vanilla_clip", "accuracy": 0.1},
        {"system": "fashionclip_only", "accuracy": 0.2},
        {"system": "full_pipeline", "accuracy": 0.7},
    ]}
    assert comparison_chart(results, tmp_path / "c.png").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_figures.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write the implementation**

```python
# fashion_retrieval/evaluation/figures.py
"""Figures for the write-up."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from fashion_retrieval import config  # noqa: E402

_SYSTEM_LABELS = {"vanilla_clip": "Vanilla CLIP", "fashionclip_only": "FashionCLIP",
                  "full_pipeline": "Full pipeline"}


def result_grid(query: str, paths: list[str], dest: Path, cols: int = 5) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cols = max(1, cols)
    fig, axes = plt.subplots(1, cols, figsize=(3 * cols, 3.6))
    axes = [axes] if cols == 1 else list(axes)
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < len(paths):
            try:
                ax.imshow(Image.open(paths[i]).convert("RGB"))
                ax.set_title(f"#{i + 1}", fontsize=9)
            except Exception:
                ax.text(0.5, 0.5, "missing", ha="center", va="center")
    fig.suptitle(query, fontsize=11)
    fig.tight_layout()
    fig.savefig(dest, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return dest


def comparison_chart(results: dict, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = results["compositional"]
    names = [_SYSTEM_LABELS.get(r["system"], r["system"]) for r in rows]
    values = [r["accuracy"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=["#9aa0a6", "#5b8ff9", "#2fb37a"])
    ax.set_ylabel("Compositional accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Correct composition ranked in, swapped ranked out")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)
    return dest


def write_all(results: dict, records: dict) -> None:
    out = config.OUTPUTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    comparison_chart(results, out / "compositional_comparison.png")
    for i, (query, by_system) in enumerate(results["eval_queries"].items()):
        paths = [records[j].path for j in by_system.get("full_pipeline", []) if j in records]
        result_grid(query, paths, out / f"eval_query_{i + 1}.png")
    print(f"figures written to {out}")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_figures.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Generate the real figures**

Run: `./.venv/Scripts/python.exe -m fashion_retrieval.cli evaluate --figures`
Expected: `outputs/figures/` holds `compositional_comparison.png` and five `eval_query_*.png` grids. **Open them.** If the grids look wrong, the numbers are lying.

- [ ] **Step 6: Commit**

```bash
git add fashion_retrieval/evaluation/figures.py tests/test_figures.py outputs/figures/
git commit -m "feat: add benchmark figures and result grids"
```

---

## Task 23: README and full test run

**Files:**
- Create: `README.md`, `requirements.txt`, `pytest.ini`

- [ ] **Step 1: Run the whole suite**

Run: `./.venv/Scripts/python.exe -m pytest tests/ -v`
Expected: all pass. Fix anything that doesn't before writing the README.

- [ ] **Step 2: Freeze dependencies**

Run:
```bash
./.venv/Scripts/python.exe -m pip freeze | grep -Ei "torch|transformers|qdrant|openai|pillow|numpy|scikit-learn|scipy|matplotlib|tqdm|pytest" > requirements.txt
cat requirements.txt
```

- [ ] **Step 3: Write pytest.ini**

```ini
# pytest.ini
[pytest]
testpaths = tests
python_files = test_*.py
addopts = -q
```

- [ ] **Step 4: Write the README**

```markdown
# Multimodal Fashion & Context Retrieval

Text-to-image search over ~1,400 fashion and context images. Handles
multi-attribute queries ("a red tie and a white shirt in a formal setting")
by binding colour to garment regions rather than to a global image vector.

## The problem with vanilla CLIP

CLIP encodes an image into one vector, so colour is not attached to any
particular garment. "A red shirt with blue pants" and "a blue shirt with red
pants" contain identical words and score almost identically. The brief calls
this out, and it is what this system is built to fix.

## Approach

Two-stage retrieval:

1. **Recall** — FashionCLIP embeds the query; ANN returns the top-100.
   Sublinear in corpus size. This is the stage that scales.
2. **Compositional rerank** — the query is parsed into typed slots
   (`{tie: red, shirt: white, scene: office}`), each slot is bound to at most
   one segmented garment region by Hungarian matching, and the image is scored
   on that binding plus scene and formality. Touches a fixed 100 candidates,
   so its cost is constant whether the corpus holds 1k images or 1M.

At index time every image becomes a structured record: garment regions with
LAB-derived colours measured from the garment's own pixels, a scene label, a
formality score, and a VLM caption.

## Quickstart

    python -m venv .venv
    ./.venv/Scripts/python.exe -m pip install -r requirements.txt
    echo "OPENROUTER_API_KEY=sk-or-..." > .env      # optional; falls back to rules

    ./.venv/Scripts/python.exe -m fashion_retrieval.cli index
    ./.venv/Scripts/python.exe -m fashion_retrieval.cli search "a red tie and a white shirt in a formal setting" --explain
    ./.venv/Scripts/python.exe -m fashion_retrieval.cli evaluate --figures

## Layout

    fashion_retrieval/indexer/     segmentation, colour, embedding, captioning, storage
    fashion_retrieval/retriever/   query parsing, binding score, two-stage search
    fashion_retrieval/evaluation/  ground truth, baselines, metrics, figures
    fashion_retrieval/config.py    every path, model ID, weight and vocabulary

Logic is separated from data: no module hardcodes a path, a query, or a corpus
assumption.

## Data

- **Fashionpedia val** (1,158 images) — garments and colours, with GT masks and
  46 categories. Studio imagery.
- **Openverse** (~300 images, CC0/CC-BY) — offices, streets, parks, homes.
  Fashionpedia alone cannot answer the brief's location queries.

Two findings worth stating plainly:

- **Fashionpedia has no colour labels.** None of its 294 attributes is a colour.
  Colour ground truth is therefore produced by a VLM over GT-mask crops, kept
  independent of the retrieval path (which uses LAB over *predicted* masks).
  The labeller's own accuracy is measured against a hand-checked sample and
  reported — see the write-up.
- **The Unsplash Lite Dataset was rejected on licensing.** Its terms forbid
  disclosing any portion of the data and scope the grant to internal training,
  which a published write-up cannot satisfy. Openverse's CC images can be shown.

## Testing

    ./.venv/Scripts/python.exe -m pytest tests/

`color.py`, `score.py`, `metrics.py` and the rule parser are pure functions and
test without a GPU or an API key.

## Known limitations

See the write-up. In short: segmentation quality bounds everything downstream;
LAB naming struggles on patterned garments (handled by abstaining rather than
guessing); and scoring weights are fixed constants, not learned.
```

- [ ] **Step 5: Commit**

```bash
git add README.md requirements.txt pytest.ini
git commit -m "docs: add README, pinned requirements and pytest config"
```

---

## Task 24: Write-up source

**Files:**
- Create: `docs/writeup.md`

- [ ] **Step 1: Draft the write-up**

Cover, in this order, using the **real numbers** from `outputs/benchmark.json`:

1. **Approaches considered** — (a) FashionCLIP + slot decomposition with late fusion, (b) region-grounded compositional retrieval, (c) caption-and-embed text-to-text. Trade-offs and when each is right.
2. **Chosen architecture** — two-stage; why (b) reranking (a) rather than either alone.
3. **How it handles fashion queries** — walk "a red tie and a white shirt in a formal setting" end to end, from parse through binding to final score.
4. **Results** — the two tables and the compositional chart. Report the labeller validation number and state that every colour metric is bounded by it.
5. **Limitations** — honestly. Segmentation bounds everything; LAB abstains on patterns; weights are fixed, not learned; the corpus is ~1.4k images, not 1M.
6. **Future work — locations and weather.** Scene is already a slot with its own prompt set, so a city or weather axis is a new prompt list plus a payload field, not a new architecture. Note that geo metadata is sparse in practice, so a zero-shot visual read beats trusting EXIF.
7. **Future work — precision.** Learn the scoring weights on a held-out split; swap the segmenter for a stronger one and re-measure the ceiling; add hard-negative mining over swapped pairs; calibrate colour naming per-garment-material.
8. **Scalability** — Stage 1 is ANN (sublinear); Stage 2 is O(RECALL_K), constant in corpus size. At 1M images the changes are: Qdrant server instead of local mode, quantised vectors, and a batched offline index build. The retrieval logic is unchanged.

- [ ] **Step 2: Hand to the user for voice editing**

The user reviews and adjusts phrasing before PDF conversion. **Do not convert to PDF first** — an unedited write-up in the wrong voice is worse than no draft.

- [ ] **Step 3: Commit**

```bash
git add docs/writeup.md
git commit -m "docs: add write-up source"
```

---

## Self-Review Notes

**Spec coverage check:**

| Spec requirement | Task |
|---|---|
| Fashionpedia val, S3 not HF mirror | 6 |
| Openverse context images, licence captured | 7 |
| SegFormer-b3-fashion segmentation | 9 |
| Per-region FashionCLIP embedding | 8, 13 |
| LAB colour from masked pixels | 2 |
| Scene + formality | 10 |
| VLM captions | 11 |
| Qdrant named vectors, two collections | 12 |
| Stage 1 ANN recall | 14 |
| Stage 2 Hungarian binding | 3, 14 |
| LLM parser + rule fallback | 4, 5 |
| Colour GT via VLM over GT masks | 17 |
| Labeller validation | 17 |
| Vanilla CLIP + FashionCLIP baselines | 20 |
| P@5/P@10/MRR | 18, 21 |
| Compositional swapped-pair test set | 19, 21 |
| Five graded queries + grids | 16, 21, 22 |
| PDF write-up source | 24 |
| Scalability rationale | 23, 24 |

No gaps.

**Ordering note:** Task 16 (full index build) precedes the evaluation tasks because they need a populated index. Task 17 (colour labelling) can run in parallel with 16 — it reads GT masks, not the index.

**Cost:** ~1,400 captions + ~3,000 colour labels through Gemini Flash ≈ $1–2 total. Both are cached; reruns are free.
