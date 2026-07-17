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


def _openverse_entries() -> list[CorpusEntry]:
    """Read the local sidecar rather than re-hitting the API.

    fetch_all() is a ~4 minute throttled crawl (Openverse allows 20 searches a
    minute), and it is not deterministic -- search ranking shifts, so a re-fetch
    would quietly return a different corpus than the one already indexed. The
    images are on disk and their attribution is in the sidecar, so use those and
    only crawl when they are genuinely absent.
    """
    sidecar = config.CACHE / "openverse_refs.json"
    image_dir = config.IMAGES / "openverse"

    if sidecar.exists() and image_dir.exists():
        refs = json.loads(sidecar.read_text(encoding="utf-8"))
        entries = []
        for r in refs:
            path = image_dir / f"{r['image_id']}.jpg"
            if path.exists():  # a few downloads fail; the sidecar lists intent, not fact
                entries.append(CorpusEntry(image_id=r["image_id"], path=str(path),
                                           source="openverse",
                                           attribution=r.get("attribution")))
        if entries:
            return entries

    from fashion_retrieval.indexer.openverse import fetch_all
    refs, paths = fetch_all()
    by_id = {r.image_id: r for r in refs}
    return [CorpusEntry(image_id=iid, path=str(p), source="openverse",
                        attribution=by_id[iid].attribution)
            for iid, p in paths.items()]


def build_manifest() -> list[CorpusEntry]:
    from fashion_retrieval.indexer.fashionpedia import extract_images

    entries = [CorpusEntry(image_id=f"fp_{img_id}", path=str(p), source="fashionpedia")
               for img_id, p in extract_images().items()]
    entries += _openverse_entries()
    save_manifest(entries)
    return entries
