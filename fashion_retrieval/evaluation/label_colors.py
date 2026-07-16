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


class LabellerUnavailable(RuntimeError):
    """The labeller could not answer -- as opposed to answering 'no dominant colour'."""


def label_crop(path: Path, llm, model: str | None = None) -> str | None:
    """Return a colour name, or None when the garment genuinely has no dominant
    colour. Raises LabellerUnavailable if the API failed.

    The distinction is the whole point. Swallowing API errors as None silently
    turns "the labeller is broken" into "this garment is patterned", and the
    ground truth quietly fills with abstentions that are really outages. That
    happened: an OpenRouter 402 (out of credits) wrote 2042 false abstentions
    and cut the benchmark from 751 regions to 127, with no error raised.
    """
    try:
        out = llm.json(_PROMPT, _SCHEMA, model=model or config.CAPTION_MODEL,
                       image_b64=encode_image(path, max_side=256))
    except Exception as e:
        raise LabellerUnavailable(f"{type(e).__name__}: {e}") from e
    color = str(out["color"]).strip().lower()
    return color if color in _VALID else None  # a real abstention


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


def _crops_to_label(min_area_frac: float, limit: int | None) -> tuple[list[dict], dict]:
    """Rasterise GT masks and write one crop per garment. CPU-bound, done once."""
    from tqdm import tqdm

    from fashion_retrieval.indexer.fashionpedia import (extract_images, gt_regions_for_image,
                                                        load_annotations)

    ann = load_annotations()
    paths = extract_images()
    tmp = config.CACHE / "gt_crops"
    tmp.mkdir(parents=True, exist_ok=True)

    images = ann.images[:limit] if limit else ann.images
    jobs = []
    for meta in tqdm(images, desc="cropping GT regions"):
        img_id = meta["id"]
        if img_id not in paths:
            continue
        image = None
        for i, region in enumerate(gt_regions_for_image(ann, img_id)):
            if region.mask.mean() < min_area_frac:
                continue
            crop_path = tmp / f"{img_id}_{i}.jpg"
            if not crop_path.exists():
                if image is None:
                    image = Image.open(paths[img_id]).convert("RGB")
                crop_gt_region(image, region.mask).save(crop_path, quality=85)
            jobs.append({"key": f"{img_id}#{i}", "image_id": f"fp_{img_id}",
                         "crop": crop_path, "category": region.category,
                         "area_frac": float(region.mask.mean())})
    return jobs, ann


def label_corpus(min_area_frac: float = 0.02, limit: int | None = None,
                 workers: int = 12) -> dict:
    """Label every sufficiently large GT garment region. Cached and resumable.

    The VLM calls are independent and network-bound, so they run concurrently:
    sequentially this is ~3000 calls at ~2s each (near two hours), which is all
    latency and no compute. Cropping stays single-threaded -- it is CPU work and
    only happens once.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from tqdm import tqdm

    from fashion_retrieval.llm import OpenRouterLLM

    jobs, _ = _crops_to_label(min_area_frac, limit)
    cache = ColorLabelCache()
    llm = OpenRouterLLM()

    todo = [j for j in jobs if j["key"] not in cache.data]
    print(f"{len(jobs) - len(todo)} cached, {len(todo)} to label")

    if todo:
        failures = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(label_crop, j["crop"], llm): j for j in todo}
            done = 0
            for fut in tqdm(as_completed(futures), total=len(futures), desc="labelling"):
                job = futures[fut]
                try:
                    cache.data[job["key"]] = fut.result()
                except LabellerUnavailable:
                    # Do NOT cache this: an outage is not a label. Caching it
                    # would bake an API failure into the ground truth forever.
                    failures += 1
                done += 1
                if done % 100 == 0:  # checkpoint: a crash must not lose paid work
                    cache.flush()
        cache.flush()
        if failures:
            rate = failures / len(todo)
            print(f"\nWARNING: labeller failed on {failures}/{len(todo)} crops ({rate:.0%}). "
                  f"Those crops are NOT cached and will be retried on the next run.")
            if rate > 0.2:
                raise LabellerUnavailable(
                    f"{rate:.0%} of labelling calls failed -- refusing to write ground truth "
                    f"from a broken labeller. Check API credits/limits and re-run.")

    labels: dict[str, list[dict]] = {}
    for j in jobs:
        color = cache.data.get(j["key"])
        if color:
            labels.setdefault(j["image_id"], []).append(
                {"category": j["category"], "color": color, "area_frac": j["area_frac"]})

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
        raw_id = p["image_id"].replace("fp_", "")
        idx = p["key"].split("#")[1]
        p["crop"] = str(config.CACHE / "gt_crops" / f"{raw_id}_{idx}.jpg")
        p["human_verdict"] = ""  # fill with "y" or the correct colour
    dest = config.OUTPUTS / "labeller_validation.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(picked, indent=1), encoding="utf-8")
    return dest
