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
