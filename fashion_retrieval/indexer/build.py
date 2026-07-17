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
    """Crop to the garment's bounding box and blank everything outside its mask.

    The masked-out pixels go to black, which is imperfect -- a black garment
    blends into its own backdrop, so the region embedding for dark clothing
    carries less signal than for light. It is still better than leaving the
    background in, which would let the scene leak into a garment's embedding.
    Colour naming does NOT depend on this: name_color reads the full image
    through the mask, so it never sees the blanked pixels.
    """
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    arr = np.array(image)
    box = arr[y0:y1 + 1, x0:x1 + 1].copy()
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
    skipped: list[tuple[str, str]] = []
    for entry in tqdm(todo, desc="indexing"):
        try:
            record = _index_one(entry, embedder, segmenter, tagger, cache, llm)
        except Exception as e:
            skipped.append((entry.image_id, f"{type(e).__name__}: {e}"))
            continue
        batch.append(record)
        if len(batch) >= 32:
            store.upsert(batch)
            batch = []
    if batch:
        store.upsert(batch)

    # Report skips loudly and in aggregate. Per-image prints scroll past inside a
    # progress bar, and a silently tiny index is the failure mode that would
    # invalidate every downstream metric without ever raising.
    if skipped:
        print(f"\nWARNING: skipped {len(skipped)} of {len(todo)} images "
              f"({len(skipped) / len(todo):.1%})")
        for image_id, err in skipped[:10]:
            print(f"  {image_id}: {err}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")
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
