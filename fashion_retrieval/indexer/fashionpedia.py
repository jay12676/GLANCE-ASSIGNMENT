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


def _rle_counts(counts: str | bytes) -> list[int]:
    """Decode COCO's compressed-RLE `counts` string (LEB128-ish, 5 bits per char).

    Values from the third onward are stored as deltas against the value two
    positions back. Mirrors cocoapi's rleFrString so we need not build
    pycocotools (a C extension) just to read 3% of the annotations.
    """
    if isinstance(counts, bytes):
        counts = counts.decode("ascii")
    cnts: list[int] = []
    p = 0
    while p < len(counts):
        x, k, more = 0, 0, 1
        while more:
            c = ord(counts[p]) - 48
            x |= (c & 0x1F) << (5 * k)
            more = c & 0x20
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)  # sign-extend
        if len(cnts) > 2:
            x += cnts[len(cnts) - 2]
        cnts.append(x)
    return cnts


def _decode_rle(seg: dict) -> np.ndarray:
    """RLE runs alternate off/on and are laid out column-major."""
    h, w = seg["size"]
    flat = np.zeros(h * w, dtype=bool)
    idx, val = 0, False
    for c in _rle_counts(seg["counts"]):
        flat[idx:idx + c] = val
        idx += c
        val = not val
    return flat.reshape((h, w), order="F")


def decode_segmentation(seg, height: int, width: int) -> np.ndarray:
    """Decode a Fashionpedia segmentation to a boolean mask.

    Most annotations are polygons -- flat [x1,y1,x2,y2,...] lists. But 286 of
    the val split's 8,781 are compressed RLE dicts instead, and `iscrowd` is 0
    for every one of them, so the encoding must be sniffed from the value's
    type rather than read off a flag.
    """
    if isinstance(seg, str):
        seg = json.loads(seg)
    if isinstance(seg, dict):
        return _decode_rle(seg)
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
