# Multimodal Fashion & Context Retrieval

Text-to-image search over ~1,455 fashion and context images. Handles
multi-attribute queries ("a red tie and a white shirt in a formal setting") by
binding colour to garment **regions** rather than to a global image vector.

## The problem with vanilla CLIP

CLIP encodes an image into one vector, so colour is not attached to any
particular garment. "A red shirt with blue pants" and "a blue shirt with red
pants" are the same bag of words and score almost identically. The assignment
brief calls this out, and it is what this system is built to fix.

## Approach

Two-stage retrieval:

1. **Recall** — FashionCLIP embeds the query; ANN returns the top-100.
   Sublinear in corpus size. This is the stage that scales.
2. **Compositional rerank** — the query is parsed into typed slots
   (`{tie: red, shirt: white, scene: office}`), each slot is bound to at most
   one segmented garment region by Hungarian matching, and the image is scored
   on that binding plus scene and formality. Touches a fixed 100 candidates, so
   its cost is constant whether the corpus holds 1k images or 1M.

At index time every image becomes a structured record: garment regions with
LAB-derived colours measured from the garment's own pixels, a scene label, a
formality score, and optionally a VLM caption.

The mechanism in one line — `retriever/score.py`:

```python
# A "red shirt" slot can only be satisfied by a region that IS a shirt and
# whose OWN pixels are red. The assignment is one-to-one, so swapping the
# colours breaks the match.
rows, cols = linear_sum_assignment(cost)
```

## Quickstart

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
echo "OPENROUTER_API_KEY=sk-or-..." > .env      # optional; falls back to rules

./.venv/Scripts/python.exe -m fashion_retrieval.cli index
./.venv/Scripts/python.exe -m fashion_retrieval.cli search \
    "a red tie and a white shirt in a formal setting" --explain
./.venv/Scripts/python.exe -m fashion_retrieval.cli evaluate --figures
```

## Layout

```
fashion_retrieval/indexer/     segmentation, colour, embedding, captioning, storage
fashion_retrieval/retriever/   query parsing, binding score, two-stage search
fashion_retrieval/evaluation/  ground truth, baselines, metrics, figures
fashion_retrieval/config.py    every path, model ID, weight and vocabulary
```

Logic is separated from data: no module hardcodes a path, a query, or a corpus
assumption. `color.py`, `score.py`, `metrics.py` and the rule parser are pure
functions — they test in milliseconds without a GPU or an API key.

## Data

- **Fashionpedia val** (1,158 images) — garments and colours, with GT masks and
  46 categories. Studio imagery.
- **Openverse** (297 images, CC0/CC-BY) — offices, streets, parks, homes.
  Fashionpedia alone cannot answer the brief's location queries.

Three findings worth stating plainly, because each changed the design:

- **Fashionpedia has no colour labels.** None of its 294 attributes is a colour
  — the ontology covers silhouette, neckline, length, pattern, material and 153
  garment nicknames. Colour ground truth is therefore produced by a VLM over
  GT-mask crops, kept independent of the retrieval path (which uses LAB over
  *predicted* masks). Different masks, different mechanism — so the benchmark
  does not grade the colour extractor against itself.
- **3.3% of Fashionpedia annotations are RLE, not polygons** (286 of 8,781),
  and `iscrowd` is `0` on every one of them, so the encoding must be sniffed by
  type. Decoding them as polygons silently corrupts those masks.
- **The Unsplash Lite Dataset was rejected on licensing.** Its terms forbid
  disclosing any portion of the data and scope the grant to internal training,
  which a published write-up cannot satisfy. (Note the Unsplash *Dataset terms*
  and the Unsplash *photo License* are different documents with materially
  different permissions.) Openverse's CC images can be shown.

## Testing

```bash
./.venv/Scripts/python.exe -m pytest tests/
```

Many tests are regressions for bugs found by adversarial probing — each one
documents a real defect that degraded results silently rather than crashing.
See `test_color.py::test_shaded_garment_keeps_its_true_color_name` and
`test_score.py::test_neighbour_colour_beats_abstention`.

## Known limitations

- Segmentation quality bounds everything downstream.
- Under heavy shading (35% brightness) a red garment reads as maroon: chroma
  collapses with lightness in sRGB, so no L* weighting rescues it. Handled by
  neighbour credit in scoring rather than pretended away.
- Region crops blank non-garment pixels to black, so dark clothing carries less
  embedding signal than light.
- Scoring weights are fixed constants, not learned.
- The corpus is ~1,455 images, not 1M. The retrieval logic is unchanged at that
  scale; the deployment is not (see the write-up).
