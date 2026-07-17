# Multimodal Fashion & Context Retrieval

Glance ML Internship Assignment
Repository: https://github.com/jay12676/GLANCE-ASSIGNMENT

---

## The problem

The task is to retrieve images from a description of what someone is wearing, where they are, and roughly what the outfit is going for.

The brief points at the hard part, and it points at the right one. CLIP turns an image into a single vector. Nothing in that vector attaches a colour to a particular garment, so "a red shirt with blue pants" and "a blue shirt with red pants" are the same words in a different order and land in almost the same place. I built a test for exactly this and vanilla CLIP scores 2.5% on it. It is not badly tuned. It cannot represent the difference.

Everything here follows from trying to fix that one thing.

## Approaches I considered

The obvious first move is to swap CLIP for FashionCLIP, which is fine-tuned on about 800k fashion pairs, then have an LLM split the query into slots and score each slot against the image. This is cheap and it does help — FashionCLIP knows what a peplum is and vanilla CLIP does not. But it does not fix the actual problem. The slots still get compared to one global image vector, so the swapped query still collides with the correct one. It is a better bag of words, not a binding mechanism. Worth doing if your queries are single-attribute and you care mostly about latency.

The second option is to caption every image with a VLM and do text-to-text retrieval. Language binds colour to garment naturally, so compositionality comes for free, and it generalises well. The problem is that it is lossy in a way you cannot recover from: anything the captioner fails to mention is permanently invisible to search. It is also slow and expensive to index. Reasonable for a small corpus with open-ended queries and no segmenter available.

The third option, and the one I built, is to stop treating the image as one thing. Segment the garments, and for each one store what it is, what colour it actually is, and an embedding — so an image becomes `[(shirt, blue, ...), (pants, red, ...)]` rather than a single vector. Then a query slot can be matched against a specific garment. This genuinely fixes binding. The costs are real: indexing is much heavier, and the segmenter becomes a ceiling on everything downstream.

I ended up combining the first and third. Region matching is expensive, so it cannot run over the whole corpus. FashionCLIP retrieves a shortlist, and the region logic reranks it. Captions are stored as an extra signal but are not the index, for the lossiness reason above.

## What I built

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

Stage one embeds the query with FashionCLIP and pulls the nearest 100 images. This is an ANN lookup, so it is sublinear, and it is the only part whose cost grows with the corpus.

Stage two does the work. The query gets parsed into typed slots, and each slot is assigned to at most one region using Hungarian matching. A "red shirt" slot only scores if there is a region that is a shirt and whose own pixels are red. The assignment has to be one-to-one — otherwise a single red shirt would happily satisfy both "red shirt" and "red tie" in the same query, which is the same class of mistake I was trying to fix in the first place.

The split matters for a practical reason. Stage two only ever sees 100 candidates regardless of how big the corpus gets, so the expensive part has a fixed cost. There is a test that enforces this.

The detail that makes any of it work is how colour is measured. It comes from the garment's own pixels, clustered in LAB space, where euclidean distance roughly tracks how different two colours look to a person. Not from a global vector, and not from the words in the filename.

## Results

The corpus is 1,455 images — 1,158 from Fashionpedia plus 297 from Openverse — giving 4,510 garment regions, about 3 per image.

One caveat up front, because it qualifies every number below. These runs used the rule-based fallback parser rather than the LLM one, because my API credits ran out before the final run. The LLM parser is the primary path, so what follows is the system's degraded path — a floor rather than a ceiling. All three systems were measured identically, so the comparison is still fair; only the absolute numbers are pessimistic.

### Compositional retrieval

This is the test I care about. For an image with a red shirt and blue pants, I ask for both "a red shirt and blue pants" and the swap. A pair only counts if the image ranks in the top 5 for the correct phrasing and out of the top 5 for the swap. Both queries contain identical words — there is a test asserting this — so nothing that works on word frequency can tell them apart. 121 pairs.

| System | Accuracy | Correct-hit | Swap-reject |
|---|---|---|---|
| Vanilla CLIP | 0.025 | 0.289 | 0.711 |
| FashionCLIP only | 0.083 | 0.306 | 0.760 |
| Full pipeline | 0.256 | 0.364 | 0.893 |

That is 10.3× vanilla CLIP and 3.1× FashionCLIP on its own.

The swap-reject column is the one that tells the story. Vanilla CLIP fails to reject the swapped phrasing 29% of the time. Throwing a domain-adapted encoder at it barely moves that — 0.711 to 0.760 — which is the point: the problem was never fashion vocabulary. Binding is what moves it, to 0.893.

### Attribute queries

| System | P@5 | P@10 | MRR |
|---|---|---|---|
| Vanilla CLIP | 0.179 | 0.123 | 0.383 |
| FashionCLIP only | 0.181 | 0.137 | 0.406 |
| Full pipeline | 0.192 | 0.149 | 0.418 |

The gains here are small, and they should be. Binding only helps when there is something to bind, and "a blue shirt" has no composition to get wrong. I would rather report a small honest number than find a way to make this table look better.

### The five graded queries

Four of the five work well; the grids are in `outputs/figures/`. "A person in a bright yellow raincoat" returns an actual yellow raincoat at rank 1, and four of the top five are yellow outerwear.

The fifth — "a red tie and a white shirt in a formal setting" — does not, and the reason is worth more than the failure. Out of 4,510 indexed regions, 2 are ties, and none of them are red. Ties take up between 0.6% and 1.2% of an image, so my 0.5% minimum area filter drops most of them before they ever reach the index. I re-segmented 25 office images at a threshold ten times lower to check whether the filter was the culprit, and found exactly one more tie. It was black.

So the query is unanswerable given this corpus, and that is a data problem rather than an algorithm problem. The system does the sensible thing with what it has and returns white shirts in formal settings.

## What the data turned out to be

Three things I only found by checking, each of which changed the design.

Fashionpedia has no colour labels. Not few — none. All 294 attributes describe silhouette, neckline, length, pattern, material, and 153 garment nicknames, and not one of them is a colour. This kills the obvious plan of reading colour ground truth off the annotations. So colour ground truth comes from a VLM run over ground-truth mask crops instead. That keeps it independent of the retrieval path, which derives colour from LAB clustering over predicted masks — different masks, different mechanism. Otherwise I would have been grading my colour extractor against itself and the numbers would have meant nothing.

286 of the 8,781 annotations are RLE-encoded rather than polygons, and `iscrowd` is 0 on every single one of them, so the flag gives you no warning. Decoding them as polygons does not crash. It just silently produces garbage masks for 3.3% of the data.

And the dataset the brief links cannot answer the queries the brief grades. Fashionpedia is studio and runway imagery; two of the five queries are about location. That is why I blended in Openverse. My first attempt at that was bad in an instructive way — only 47% of the context images had a person in them, and the "home" bucket had none at all, because 57 of its 75 images were empty house listings from a single estate agent. The queries were place-first ("person relaxing at home living room"), and Openverse ranks on tags, where a photo of a sofa beats a photo of someone sitting on one. Rewriting them people-first and capping how many images any one uploader could contribute took it to 91%, and home to 5 of 8.

## Where it falls short

The segmenter caps everything downstream. 15 out of 400 images produce no regions at all and fall back to recall only.

Colour naming breaks under heavy shading. At 35% brightness a red garment reads as maroon, because in sRGB chroma collapses along with lightness, so no amount of weighting the lightness channel rescues it. I handle this by giving neighbouring colours partial credit in scoring rather than pretending it does not happen.

Region crops blank out non-garment pixels to black, which means dark clothing carries less signal than light clothing. It is still better than leaving the background in and letting the room leak into the garment's embedding.

The scoring weights are constants I chose once. They are not learned.

The colour labeller is itself a model and I have not measured how often it is wrong. There is a `validate_labeller()` that emits a 100-crop worksheet for hand-checking; until someone fills it in, every colour metric here is bounded by an error rate I do not know. I would rather say that than quietly not mention it.

## Future work

### Locations and weather

This is the part the architecture already handles, more or less by accident of keeping scene zero-shot instead of training a classifier. Scene is just a slot with a set of text prompts behind it, so a new axis is a new prompt list plus a payload field.

Weather is the easy case: add `WEATHER_LABELS = ["rain", "snow", "bright sun", "overcast"]`, tag it exactly the way scene is tagged, and add a weather term to the final score, which already drops and renormalises terms the query does not mention. "A raincoat in the rain" then works without touching the retrieval logic.

Cities and places have two possible sources and I would trust the visual one. Geo metadata is the obvious choice and it is unreliable in practice — when I looked at the Unsplash dataset while sourcing images, only 31% of rows had coordinates and 5% had a landmark. A zero-shot read over landmark prompts will beat trusting EXIF that is mostly absent. Store city and country as filterable payload so Qdrant applies them during graph traversal rather than filtering afterwards, which is one of the reasons I picked it.

The general shape: anything expressible as a text prompt is a config change, not an architecture change.

### Precision

In the order I would actually do them:

Fix the corpus before touching the model. The red-tie failure is a missing-data problem, and no amount of tuning fixes an image that is not there. Sourcing garment-balanced images is the highest-leverage and lowest-effort thing on this list.

Learn the scoring weights on a held-out split instead of picking them by hand.

Improve segmentation, since it bounds everything else. Worth measuring what ceiling a stronger segmenter lifts before investing anywhere downstream.

Mine hard negatives from the swapped pairs. I already generate them for evaluation, and they are exactly the training signal a learned reranker wants.

Calibrate colour per material — satin, denim and wool of nominally the same colour sit in noticeably different parts of LAB space.

Validate the labeller and publish the bound. Cheap, and it makes every other number here worth more.

### Scaling to a million images

The retrieval logic does not change. Stage one is ANN and sublinear. Stage two is fixed at 100 candidates regardless of corpus size, and there is a test that enforces it.

What changes is deployment. Qdrant would move from local mode to a server — local mode is single-process, and I deadlocked on its lock during development, which is a fairly direct demonstration of why. Vectors would want quantising, since a million 512-dimensional float32 vectors is about 2GB. Indexing is embarrassingly parallel and ran at roughly 1.2 seconds per image on one laptop GPU, so it batches out across machines without any cleverness. Region points scale at roughly 3× the image count, so a million images means budgeting for about 3 million region points.

## Notes on the code

Logic is kept separate from data throughout — no module hardcodes a path, a query, or an assumption about the corpus. The four pieces carrying the actual ML logic (colour naming, the binding score, the metrics, and the rule parser) are pure functions, so they test in milliseconds without a GPU or an API key.

There are about 100 tests, and a lot of them are regressions for bugs that did not crash. That is the thing I would take away from building this. Three examples:

Shaded garments were losing their colour entirely. K-means splits a shaded garment across several clusters, and I was reporting the biggest cluster, so a garment that was obviously one colour scored about 1/k confidence and fell below the threshold where the system treats a region as colour-agnostic. A shaded red garment came out as maroon at 0.34 confidence, just under the 0.35 cutoff, and got discarded. Aggregating by colour anchor instead of by cluster, and down-weighting lightness, gets it to red at 0.70.

The scoring function was punishing the model for knowing things. Neighbour credit was set to 0.45 and abstention to 0.5, which meant a region confidently identified as navy scored worse against a "blue" query than a region we could not identify at all.

And the one that actually cost me results: the colour labeller caught every exception and returned `None`. But `None` already meant something — "this garment is patterned, no dominant colour". So when OpenRouter started returning 402 for insufficient credits, every failed call was silently recorded as a legitimate abstention. It wrote 2,042 false labels and cut the ground truth from 751 regions to 127. Nothing raised, nothing crashed, the numbers just quietly got smaller and stayed believable. It now raises on failure, never caches one, and refuses to write ground truth at all if more than 20% of calls fail.

That is the pattern worth internalising. In a pipeline like this the dangerous failures do not announce themselves — they hand you a plausible number and let you build on it.
