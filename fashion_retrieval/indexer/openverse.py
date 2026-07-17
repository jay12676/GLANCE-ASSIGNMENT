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


# Openverse allows 20 searches/minute anonymously. Self-throttle to just under
# that: exponential backoff cannot recover from a per-minute limit, because the
# window doesn't reset on retry -- it just burns attempts.
_MIN_INTERVAL = 3.2
_last_request = 0.0


def _get(url: str, retries: int = 3) -> dict:
    global _last_request
    for attempt in range(retries):
        wait = _MIN_INTERVAL - (time.monotonic() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            # Openverse answers a burst breach with 403, not 429 -- a valid
            # request from a UA it otherwise accepts. Treat both as throttling
            # and wait the window out; retrying sooner just burns attempts.
            if e.code in (429, 403):
                time.sleep(30)
                continue
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return {}


def diversify(refs: list[ImageRef], max_per_creator: int | None = None,
              max_per_title: int | None = None) -> list[ImageRef]:
    """Cap how many images any one creator or title contributes.

    Openverse ranks by tag relevance, which rewards bulk uploaders. Without
    caps the "home" bucket filled with 57 near-identical real-estate listings
    from a single seller -- 75 images, 19 distinct titles, no people. A corpus
    can hit its count target and still carry almost no variety.
    """
    max_per_creator = max_per_creator or config.MAX_PER_CREATOR
    max_per_title = max_per_title or config.MAX_PER_TITLE
    by_creator: dict[str, int] = {}
    by_title: dict[str, int] = {}
    out = []
    for ref in refs:
        creator = (ref.attribution.get("creator") or "").strip().lower()
        title = ref.title.strip().lower()
        if creator and by_creator.get(creator, 0) >= max_per_creator:
            continue
        if title and by_title.get(title, 0) >= max_per_title:
            continue
        by_creator[creator] = by_creator.get(creator, 0) + 1
        by_title[title] = by_title.get(title, 0) + 1
        out.append(ref)
    return out


def fetch_bucket(bucket: str, queries: list[str], target: int) -> list[ImageRef]:
    """Fetch every query, then diversify, then trim.

    Order matters: diversifying before trimming means the caps drop duplicates
    rather than variety. Every query runs even once `target` is reachable --
    stopping early let one query's near-duplicates fill the bucket.
    """
    seen: dict[str, ImageRef] = {}
    for q in queries:
        for page in (1, 2, 3):
            try:
                results = parse_results(_get(build_search_url(q, page, 20)), bucket)
            except Exception as e:
                # A throttle or a dropped connection must not discard the pages
                # already collected -- this is a multi-minute throttled crawl.
                print(f"  openverse: {bucket}/{q!r} page {page} failed ({e}); continuing")
                continue
            for ref in results:
                seen.setdefault(ref.image_id, ref)
    return diversify(list(seen.values()))[:target]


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
