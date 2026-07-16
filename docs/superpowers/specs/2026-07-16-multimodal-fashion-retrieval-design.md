# Multimodal Fashion & Context Retrieval — Design

**Date:** 2026-07-16
**Status:** Approved, pending implementation plan
**Context:** Glance ML Internship Assignment

## Problem

Build a search engine that retrieves images from a fashion corpus given a natural language
query. The system must understand the garment, its color, the environment, and the style —
and must handle all of them in combination.

The assignment explicitly calls out the failure mode to beat: CLIP's weakness at
compositionality. Vanilla CLIP scores "a red shirt with blue pants" and "a blue shirt with
red pants" almost identically, because it collapses the image into a single global vector in
which color is not bound to any particular garment. Beating that binding failure is the core
ML contribution of this submission.

## Success criteria

1. The five evaluation queries in the brief return visibly correct top-5 results.
2. The full pipeline measurably beats both vanilla CLIP and bare FashionCLIP on
   Precision@5, Precision@10, and MRR.
3. The margin is largest on a dedicated compositional test set (swapped color–garment pairs).
4. Retrieval logic is architecturally sound at 1M images, and the write-up explains why.
5. Zero-shot: no query-specific training, no hand-tuned per-query rules.

## Data

### Fashionpedia (garment + color axes)

Source the **val split only**: 1,158 images, which alone clears the assignment's 500–1,000
minimum. This avoids the 3.34 GB train download and its 542 MB annotation JSON.

| Asset | URL | Size |
|---|---|---|
| Images | `https://s3.amazonaws.com/ifashionist-dataset/images/val_test2020.zip` | 236.5 MB |
| Annotations | `https://s3.amazonaws.com/ifashionist-dataset/annotations/instances_attributes_val2020.json` | 14.5 MB |

Format is COCO-style, carrying **segmentation masks and per-mask fine-grained attributes**.
The label space in the annotations is a flat 46 categories (27 garments + 19 garment parts);
the ontology headline figure of 294 attributes comes from the paper.

**Do not use the HuggingFace mirror** (`detection-datasets/fashionpedia`). It provides
bounding boxes only — no segmentation masks and no attribute labels — so it cannot support
either the region pipeline or the evaluation ground truth.

### Context images (environment axis)

Fashionpedia is overwhelmingly studio, runway, and plain-background imagery. It cannot answer
two of the five graded queries ("inside a modern office", "sitting on a park bench"). We
therefore blend in ~300 images sourced via the **Openverse API** across four environment
buckets: office interiors, urban streets, parks, and home settings.

Openverse requires **no API key and no registration** (verified: anonymous `GET
api.openverse.org/v1/images/` returns HTTP 200). We filter to `license=cc0,by` and persist
each image's license, creator, and source URL alongside it, so attribution is mechanical.

The image source sits behind an interface (`fetch(query, n) -> [ImageRef]`) with the provider
chosen by config, so swapping providers is a config change, not a rewrite.

**Why not Unsplash or Pexels — this reasoning belongs in the write-up.** Pexels was the first
choice; its key-generation endpoint was erroring. The Unsplash *Lite Dataset* looked ideal
(25k images, keyword metadata, no key) but its TERMS §3.A forbids disclosing or publishing
any portion of the data, and §2.A scopes the grant to *internal* model training. Since the
deliverable is a PDF of retrieved image grids plus a public repo, that license is
disqualifying — and it bites hardest on the location queries, where the context images *are*
the result worth showing. Note the Unsplash Dataset TERMS and the Unsplash photo License are
different documents with materially different permissions; conflating them is an easy mistake.
Openverse's CC0/CC-BY images carry no such restriction.

Final corpus: ~1,000–1,400 images.

**Consequence to state plainly in the write-up:** the dataset the brief links cannot answer
the queries the brief grades. Identifying and fixing that gap is part of the solution.

## Architecture

Two-stage retrieval: cheap dense recall over the full corpus, then expensive compositional
reranking over a fixed-size candidate set.

```
INDEX TIME                          QUERY TIME
image                               "a red tie and a white shirt in a formal setting"
  |                                   |
  ├─ segment (SegFormer-B3)           ├─ parse to slots (LLM, w/ rule-based fallback)
  ├─ per-region FashionCLIP emb       |    {tie: red, shirt: white, scene: formal}
  ├─ per-region LAB color             |
  ├─ scene emb + formality            ├─ STAGE 1: FashionCLIP ANN → top-100
  └─ VLM caption                      └─ STAGE 2: bind slots→regions (Hungarian)
  |                                            + scene + style → rerank → top-k
  └─→ Qdrant (named vectors)
```

### Indexer (`indexer/`)

Four passes per image, producing one structured record.

**1. Segmentation.** `sayeed99/segformer-b3-fashion` (SegFormer-B3, 47.3M params, 189 MB).
Its 47 classes align with Fashionpedia's own label space — shirt/blouse, pants, coat, tie,
dress, plus parts like sleeve, collar, pocket.

Note the exact model ID: hyphens, not underscores. `sayeed99/segformer_b3_fashion` does not
exist, and `sayeed99/segformer_b3_clothes` is a *different* 18-class ATR model.

We run our own segmenter rather than reading Fashionpedia's ground-truth masks. Ground-truth
masks would not generalize to the Pexels images, and using them at retrieval time would make
the evaluation circular.

**2. Per-region attributes.** For each garment mask:
- Crop to the mask, embed the crop with FashionCLIP → 512-d region vector.
- Extract color by clustering the *masked* pixels in LAB space and snapping the dominant
  cluster to a named-color anchor set.

Measuring color from the garment's own pixels — rather than inferring it from a global image
vector — is what makes color binding possible. This is the central mechanism of the design.

**3. Scene.** Whole-image CLIP embedding, plus a zero-shot scene and formality read.

**4. Caption.** One VLM pass per image via OpenRouter, stored as an auxiliary text signal.

Resulting record:

```python
{
  "image_id": ...,
  "regions": [
    {"category": "shirt", "color": "blue", "emb": [512], "bbox": ..., "area_frac": ...},
    {"category": "pants", "color": "red",  "emb": [512], "bbox": ..., "area_frac": ...},
  ],
  "scene_emb": [512],
  "scene_label": "park",
  "formality": 0.2,
  "caption": "...",
}
```

### Storage

**Qdrant in local mode** — `QdrantClient(path="...")`, no server, one constructor. Chosen over
Chroma and LanceDB on two requirements neither meets as cleanly:

- **Named vectors**: multiple vectors per point (image / scene / caption), each with its own
  size and metric. Chroma locks a collection to one vector per record.
- **Filter-during-traversal**: Qdrant's filterable HNSW applies metadata filters inside graph
  traversal. Chroma filters post-hoc with over-fetching, which degrades recall under selective
  filters.

Migration to a Qdrant server later is a one-line URL change — same client API.

Schema — two collections:

- `images`: one point per image, carrying **named vectors** `global` (FashionCLIP whole-image,
  the Stage 1 recall index), `scene`, and `caption`. Payload holds `scene_label`, `formality`,
  `caption` text, and source path.
- `regions`: one point per garment region, single vector (FashionCLIP region embedding).
  Payload holds `image_id`, `category`, `color`, `bbox`, `area_frac`.

Stage 1 searches `images.global`. Stage 2 fetches the regions for the top-100 `image_id`s by
filter and scores them in memory — no ANN needed at that point, since the candidate set is
already fixed and small.

**Known risk:** a secondary source suggests Qdrant local mode is intended for <20k points per
collection. Our corpus is ~1.4k images × ~4 regions ≈ 6k points, comfortably inside that. Not
a concern at this scale; noted for the scalability section.

### Retriever (`retriever/`)

**Stage 1 — recall.** FashionCLIP text embedding of the raw query, ANN search over the corpus,
take top-100. Sublinear in corpus size. This is the stage that scales.

**Stage 2 — compositional rerank.** Parse the query into the indexer's schema, then score
each of the 100 candidates by:
- **Slot binding**: assign each query slot to its best-matching region via Hungarian matching.
  A "red shirt" slot only scores if a region that *is* a shirt is *also* red. This is what
  vanilla CLIP cannot do.
- **Scene term**: query scene vs. image scene embedding.
- **Style term**: query formality vs. inferred formality.

Final score is a weighted combination. Weights are fixed constants chosen once, not tuned
per query.

**Query parsing.** Primary: an LLM via OpenRouter (`https://openrouter.ai/api/v1`, OpenAI
Python SDK, `base_url` override) with structured JSON output. Model slug pinned explicitly,
not floating. Fallback: a rule-based parser over a curated color/garment/scene vocabulary,
so the repo runs end-to-end without an API key. The fallback is a degraded path, not a
supported equal — the write-up should say so.

## Evaluation (`eval/`)

Ground truth is derived from Fashionpedia's annotations — legitimate, because those labels are
never visible to the retrieval path.

**Verified against the real annotation file** (1,158 images, 8,781 annotations, 46 categories,
294 attributes):

- **Garment type ground truth is free and exact.** Every annotation carries a `category_id`
  from the 46-category space plus a ground-truth segmentation mask.
- **Color ground truth does not exist.** None of the 294 attributes is a color — the ontology
  covers silhouette, neckline, length, pattern, material, and 153 garment nicknames, but not
  color. This invalidates the naive "derive ground truth from attribute labels" plan for the
  compositional benchmark, which is the headline result.

**Color labeling procedure.** Crop each garment using Fashionpedia's *ground-truth* mask, and
have a VLM name the dominant color of the crop. These labels are the color ground truth.

This is deliberately independent of the retrieval path: the pipeline derives color from LAB
clustering over *predicted* masks, while ground truth comes from a VLM over *ground-truth*
masks. Different masks, different mechanism — so the benchmark is not grading the color
extractor against itself.

**Labeler validation.** The VLM labeler is itself a model and can be wrong, so it gets
measured: hand-verify a 100-crop random sample and report labeler agreement. Every downstream
metric is bounded by that number, and the write-up states it explicitly rather than presenting
VLM output as though it were truth.

**Systems compared:**
1. Vanilla CLIP (ViT-B/32) — the baseline the brief warns against
2. FashionCLIP alone — domain adaptation, no compositional handling
3. Full pipeline — two-stage with region binding

**Metrics:** Precision@5, Precision@10, MRR.

**Compositional test set.** Programmatically constructed swapped-pair queries: for images with
two garments of known distinct colors, generate both "A-colored X with B-colored Y" and its
swap. A system without binding scores both near-identically; a system with binding separates
them. This is the sharpest evidence of the contribution and the headline chart of the PDF.

**The five brief queries** are additionally run and rendered as top-5 image grids for
qualitative inspection.

## Repository layout

```
indexer/     segmentation, region attributes, color extraction, captioning, ingest
retriever/   query parsing, two-stage search, scoring
eval/        ground truth construction, metrics, baselines, figures
data/        download scripts (gitignored payloads)
docs/        design + write-up source
```

Logic is separated from data throughout: no module hardcodes a path, a query, or a corpus
assumption. Config lives in one place.

## Deliverables

1. **PDF** — approaches and trade-offs; chosen architecture and how it handles fashion
   queries; future work covering (a) extending to locations/cities and weather, (b)
   improving precision.
2. **GitHub repo** — this codebase, documented, both pipelines runnable.

## Environment

- Python 3.12.7
- RTX 3050 Laptop, 4 GB VRAM. **PyTorch is currently the CPU-only build — must be replaced
  with the CUDA build.** FashionCLIP (605 MB) and SegFormer-B3 (189 MB) fit resident together
  in 4 GB; batch size and input resolution are the OOM knobs if we hit them.
- 159 GB free disk.
- OpenRouter API key (supplied by user). The only credential the project requires.

## Risks

| Risk | Mitigation |
|---|---|
| 4 GB VRAM OOM | Lower batch size / resolution; both models are small. VRAM estimates are from param counts, not measured. |
| Segmenter misses garments in Pexels images (full-body, cluttered) | Scene + caption signals still carry those images; region pipeline degrades gracefully to zero regions. |
| LAB color naming fails on patterns/multicolor | Store top-2 clusters per region; treat low-purity regions as color-agnostic rather than forcing a label. |
| Indexing time on a laptop GPU | Corpus is ~1.4k images, not 46k. Cache aggressively; make indexing resumable. |
| Openverse anonymous rate limits are undocumented and may be tight | Download script is resumable and caches to disk. If throttled, register for a free key (email only, no approval) to lift limits. |
| Openverse image quality is Flickr-grade, not stock-polished | Over-fetch and filter: require a person to be present via a zero-shot check before admitting an image to the corpus. |

## Out of scope

- Training or fine-tuning any model. Everything is zero-shot or off-the-shelf.
- A web UI. CLI is sufficient for both pipelines.
- Serving infrastructure, containerization, deployment.
