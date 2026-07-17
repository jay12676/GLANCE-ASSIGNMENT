# Multimodal Fashion & Context Retrieval

**Glance ML Internship Assignment**

Repository: https://github.com/jay12676/GLANCE-ASSIGNMENT

---

## 1. The problem

Retrieve images from natural language that describes *what* someone wears, *where* they are, and the *vibe* of the outfit.

The brief names the failure mode to beat, and it is the right one. CLIP encodes an image into a single global vector. Colour is never attached to any particular garment, so **"a red shirt with blue pants" and "a blue shirt with red pants" are the same bag of words and score almost identically.** Everything below is built around fixing that.

Our measurement of the baseline: vanilla CLIP scores **2.5%** on a compositional test where the correct phrasing must rank an image in and the swapped phrasing must rank it out. It is close to blind to the distinction.

---

## 2. Approaches considered

**A. FashionCLIP + LLM query decomposition, late fusion.**
Swap CLIP for FashionCLIP (fine-tuned on ~800k fashion pairs), split the query into slots, embed each slot, score as a weighted sum.
*Good:* cheap, one model, immediately better fashion vocabulary.
*Bad:* **doesn't fix compositionality.** Slots are still scored against one global image vector, so the swap still collides. It's a better bag of words, not a binding mechanism.
*When to use:* when queries are single-attribute and latency matters most.

**B. Region-grounded compositional retrieval.**
Segment garments, build a structured record per image — `[(shirt, blue, emb), (pants, red, emb)]` — measuring each colour from that garment's own pixels. Bind query slots to regions.
*Good:* genuinely fixes binding.
*Bad:* heavy indexing; quality is capped by the segmenter.
*When to use:* when compositional precision is the product.

**C. Caption-and-embed.**
VLM writes a dense caption per image; retrieve text-to-text.
*Good:* language handles binding naturally; very zero-shot.
*Bad:* lossy and expensive — whatever the captioner omits is permanently unsearchable.
*When to use:* small corpora, open-ended queries, no segmenter available.

**Chosen: B as a reranker on top of A**, with C's captions kept as an auxiliary signal rather than the index.

---

## 3. Chosen architecture

```
INDEX TIME                          QUERY TIME
image                               "a red tie and a white shirt in a formal setting"
  |                                   |
  ├─ segment (SegFormer-B3, 47 cls)   ├─ parse to slots (LLM; rule fallback)
  ├─ per-region FashionCLIP emb       |    {tie: red, shirt: white, scene: office}
  ├─ per-region LAB colour            |
  ├─ scene emb + formality            ├─ STAGE 1: FashionCLIP ANN → top-100
  └─ VLM caption                      └─ STAGE 2: bind slots→regions (Hungarian)
  |                                            + scene + formality → rerank
  └─→ Qdrant (named vectors)
```

**Stage 1 — recall.** FashionCLIP text embedding → ANN over the whole corpus → top-100. Sublinear; the only stage whose cost grows with the corpus.

**Stage 2 — compositional rerank.** Hungarian matching assigns each query slot to at most one region. A "red shirt" slot scores only if a region that *is* a shirt is *also* red. One-to-one matters: without it a single red shirt would satisfy both "red shirt" and "red tie" in one query.

**Why this split:** Stage 2 is the expensive, interesting part, and it only ever touches 100 candidates — so its cost is constant whether the corpus holds 1k images or 1M.

**The mechanism that makes it work** is measuring colour from the garment's *own pixels*, in LAB space (where Euclidean distance approximates perceptual difference), rather than inferring it from a global vector.

---

## 4. Results

Corpus: **1,455 images** (1,158 Fashionpedia + 297 Openverse), 4,510 garment regions, 3.06 regions/image.

> **Read the numbers with this caveat.** Every result below was produced with the **rule-based fallback parser**, not the LLM parser. API credits ran out before the final run. The LLM path is the primary parser and carries the zero-shot claim, so these figures represent the system's *degraded* path — the floor, not the ceiling. All three systems were measured under identical conditions, so the comparison is fair; only the absolute values are conservative.

### Compositional — the headline (121 pairs)

A pair counts as correct only if the image ranks **in** the top-5 for the correct phrasing **and out** for the swap. Both queries are literally the same bag of words (enforced by a test), so no word-frequency model can separate them.

| System | Accuracy | Correct-hit | Swap-reject |
|---|---|---|---|
| Vanilla CLIP | 0.025 | 0.289 | 0.711 |
| FashionCLIP only | 0.083 | 0.306 | 0.760 |
| **Full pipeline** | **0.256** | **0.364** | **0.893** |

**10.3× over vanilla CLIP; 3.1× over FashionCLIP alone.**

The swap-reject column is the cleanest evidence. Vanilla CLIP fails to reject the swapped phrasing 29% of the time — not because it's poorly tuned, but because it *cannot represent the difference*. Domain adaptation (FashionCLIP) barely helps: 0.711 → 0.760. Binding is what moves it: → 0.893.

### Attribute queries (75)

| System | P@5 | P@10 | MRR |
|---|---|---|---|
| Vanilla CLIP | 0.179 | 0.123 | 0.383 |
| FashionCLIP only | 0.181 | 0.137 | 0.406 |
| **Full pipeline** | **0.192** | **0.149** | **0.418** |

Modest, and honestly so. **Binding only helps when there is something to bind** — a single-garment query has no composition to get wrong. Reporting a small gain here is more useful than dressing it up.

### The five graded queries

Qualitatively strong on four of five (see `outputs/figures/`). "A person in a bright yellow raincoat" returns a literal yellow raincoat at #1, with 4/5 yellow outerwear.

**"A red tie and a white shirt in a formal setting" fails — and the diagnosis matters more than the failure.** Of 4,510 indexed regions, **2 are ties and none are red.** Ties occupy 0.6–1.2% of an image, so the 0.5% area filter drops most before indexing; re-segmenting 25 office images at a 10× lower threshold surfaced exactly one tie (black). **The query is unanswerable by this corpus, not by the algorithm.** The system correctly returns white shirts in formal settings.

---

## 5. What the data actually taught us

Three findings changed the design, and each was found by checking rather than assuming:

1. **Fashionpedia has no colour labels.** None of its 294 attributes is a colour — the ontology covers silhouette, neckline, length, pattern, material, and 153 garment nicknames. The obvious plan ("derive colour ground truth from the annotations") is impossible. Colour ground truth therefore comes from a VLM over **ground-truth mask crops**, deliberately independent of the retrieval path (LAB over **predicted** masks). Different masks, different mechanism — so the benchmark does not grade the colour extractor against itself.

2. **3.3% of Fashionpedia annotations are RLE, not polygons** (286 of 8,781), and `iscrowd` is `0` on every one, so the flag cannot distinguish them. Decoding them as polygons silently corrupts those masks.

3. **The dataset the brief links cannot answer the queries the brief grades.** Fashionpedia is studio/runway imagery; two of the five queries are location-based. Hence the Openverse blend. First attempt: only 47% of context images contained a person and the "home" bucket was 0/8 — 57 of 75 images were empty real-estate listings from one seller. Fixing the queries (people-first, not place-first) and adding per-creator caps took it to **91% / 5-of-8**.

---

## 6. Limitations

- **Segmentation quality caps everything downstream.** 15/400 images yield zero regions and fall back to recall-only.
- **Heavy shading breaks colour naming.** At 35% brightness a red garment reads as maroon — chroma collapses with lightness in sRGB, so no L\* weighting rescues it. Handled by neighbour credit in scoring rather than pretended away.
- **Region crops blank non-garment pixels to black**, so dark clothing carries less embedding signal than light.
- **Weights are fixed constants, not learned.**
- **These numbers used the rule-based parser.** API credits ran out before the final run, so the LLM parser — the primary path and the zero-shot story — is not exercised in the table above. Expect the numbers to improve.
- **The labeller is unvalidated.** `validate_labeller()` emits a 100-crop worksheet; until someone fills it in, every colour metric is bounded by an unmeasured error rate. Stated rather than hidden.

---

## 7. Future work

### Adding locations (cities, places) and weather

The architecture already anticipates this: **scene is a slot with its own prompt set**, so a new axis is a new prompt list plus a payload field — not a new architecture.

- **Weather** ("raincoat in the rain"): add `WEATHER_LABELS = ["rain", "snow", "bright sun", "overcast"]` and tag zero-shot exactly as scene is tagged. Add a `W_WEATHER` term to `final_score`, which already drops and renormalises terms the query doesn't constrain.
- **Cities/places**: two sources, and prefer the visual one. Geo metadata is tempting but sparse in practice (we measured 31% lat/long fill on the Unsplash dataset, 5% landmark). A zero-shot visual read over landmark prompts beats trusting EXIF. Store `city`/`country` as filterable payload so Qdrant applies them *during* HNSW traversal rather than post-hoc.
- **The general shape**: any new axis that can be expressed as a text prompt is a config change. That is the payoff of keeping scene zero-shot instead of training a classifier.

### Improving precision

Ranked by expected value:

1. **Fix the corpus before the model.** The red-tie failure is a data gap, not an algorithm gap. Source garment-balanced images (ties, raincoats) and re-measure. Highest leverage, lowest effort.
2. **Learn the scoring weights** on a held-out split instead of fixing `W_RECALL/W_BINDING/W_SCENE/W_FORMALITY` by hand.
3. **Segment better.** It caps everything. Try a stronger segmenter and measure the ceiling it lifts.
4. **Hard-negative mining over swapped pairs** — we already generate them for evaluation; the same pairs are training data for a learned reranker.
5. **Per-material colour calibration.** Satin, denim, and wool of the "same" colour land in different LAB neighbourhoods.
6. **Validate the labeller** and report the bound. Cheap, and it makes every other number trustworthy.

### Scalability to 1M images

The retrieval logic is unchanged. Stage 1 is ANN (sublinear). Stage 2 is O(RECALL_K) — **constant** in corpus size; a test enforces that Stage 2 never sees more than `recall_k` candidates.

What changes is deployment, not design:
- Qdrant **server** instead of local mode (local is single-process — we deadlocked on its lock during development, which is exactly the constraint that forces this).
- Quantised vectors (1M × 512 × 4B ≈ 2GB at fp32).
- Batched, distributed offline indexing — indexing is embarrassingly parallel; ours ran at ~1.2s/image on one laptop GPU.
- Region points scale ~3× image count (4,510 regions per 1,455 images), so budget ~3M region points at 1M images.

---

## 8. Engineering notes

Logic is separated from data throughout: no module hardcodes a path, a query, or a corpus assumption. `color.py`, `score.py`, `metrics.py` and the rule parser are **pure functions** — they test in milliseconds without a GPU or an API key.

**~100 tests, many of them regressions for bugs that degraded results silently rather than crashing.** A sample, because the class of bug is the point:

- **Shaded garments lost their colour.** K-means split one shaded garment across clusters and reported the largest *cluster*, so a monochrome garment scored ~1/k confidence and fell below the "colour-agnostic" threshold — discarded. A shaded red garment came out `maroon @ 0.34`, under the 0.35 cutoff. Fixed by aggregating share per *anchor* and downweighting L\*: now `red @ 0.70`.
- **Confident neighbours scored worse than knowing nothing.** `_NEIGHBOUR_CREDIT (0.45) < _UNSURE_CREDIT (0.5)` punished the model for information.
- **The API-failure/abstention conflation.** `label_crop` swallowed every exception as `None` — which also means "no dominant colour". When OpenRouter returned 402, it wrote **2,042 false abstentions** and silently cut ground truth from 751 regions to 127. No error, no crash, just quietly wrong numbers. Now it raises, never caches a failure, and refuses to write ground truth if >20% of calls fail.

That last one is the lesson of the project in miniature: **in an ML pipeline the dangerous failures don't crash — they return a plausible number.**
