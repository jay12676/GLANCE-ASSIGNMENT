"""Qdrant local-mode wrapper. The only module that talks to the DB.

Two collections. `images` carries the global vector Stage 1 searches;
`regions` carries one point per garment, fetched by filter in Stage 2.
Local mode means no server -- and swapping to a Qdrant server later is a
URL change, because the client API is identical.
"""
from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient, models

from fashion_retrieval import config
from fashion_retrieval.schema import ImageRecord, Region

IMAGES_COLLECTION = "images"
REGIONS_COLLECTION = "regions"


def _point_id(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


class Store:
    def __init__(self, path: Path | None = None, recreate: bool = False):
        self.client = QdrantClient(path=str(path or config.QDRANT_PATH))
        self._ensure(recreate)

    def _ensure(self, recreate: bool) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if recreate:
            for name in (IMAGES_COLLECTION, REGIONS_COLLECTION):
                if name in existing:
                    self.client.delete_collection(name)
            existing = set()
        vp = models.VectorParams(size=config.EMBED_DIM, distance=models.Distance.COSINE)
        if IMAGES_COLLECTION not in existing:
            self.client.create_collection(
                IMAGES_COLLECTION, vectors_config={"global": vp, "scene": vp})
        if REGIONS_COLLECTION not in existing:
            self.client.create_collection(REGIONS_COLLECTION, vectors_config=vp)

    def upsert(self, records: list[ImageRecord]) -> None:
        if not records:
            return
        self.client.upsert(IMAGES_COLLECTION, points=[
            models.PointStruct(
                id=_point_id(r.image_id),
                vector={"global": r.global_embedding, "scene": r.scene_embedding},
                payload={"image_id": r.image_id, "path": r.path, "source": r.source,
                         "scene_label": r.scene_label, "formality": r.formality,
                         "caption": r.caption, "attribution": r.attribution,
                         "n_regions": len(r.regions)},
            ) for r in records])

        region_points = [
            models.PointStruct(
                id=_point_id(f"{r.image_id}#{i}"),
                vector=reg.embedding,
                payload={"image_id": r.image_id, **{k: v for k, v in reg.to_dict().items()
                                                    if k != "embedding"}},
            )
            for r in records for i, reg in enumerate(r.regions)
        ]
        if region_points:
            self.client.upsert(REGIONS_COLLECTION, points=region_points)

    def search_global(self, vector: np.ndarray, limit: int | None = None
                      ) -> list[tuple[str, float]]:
        hits = self.client.query_points(
            IMAGES_COLLECTION, query=np.asarray(vector).tolist(), using="global",
            limit=limit or config.RECALL_K, with_payload=True).points
        return [(h.payload["image_id"], float(h.score)) for h in hits]

    def get_regions(self, image_ids: list[str]) -> dict[str, list[Region]]:
        out: dict[str, list[Region]] = {i: [] for i in image_ids}
        if not image_ids:
            return out
        points, _ = self.client.scroll(
            REGIONS_COLLECTION,
            scroll_filter=models.Filter(must=[models.FieldCondition(
                key="image_id", match=models.MatchAny(any=image_ids))]),
            limit=10_000, with_payload=True, with_vectors=False)
        for p in points:
            d = dict(p.payload)
            img = d.pop("image_id")
            d["embedding"] = []  # Stage 2 scores on category+colour; vectors aren't needed
            out.setdefault(img, []).append(Region.from_dict(d))
        return out

    def get_records(self, image_ids: list[str]) -> dict[str, ImageRecord]:
        out: dict[str, ImageRecord] = {}
        if not image_ids:
            return out
        points = self.client.retrieve(
            IMAGES_COLLECTION, ids=[_point_id(i) for i in image_ids], with_payload=True)
        for p in points:
            d = p.payload
            out[d["image_id"]] = ImageRecord(
                image_id=d["image_id"], path=d["path"], source=d["source"], regions=[],
                scene_embedding=[], global_embedding=[], scene_label=d.get("scene_label"),
                formality=d.get("formality"), caption=d.get("caption"),
                attribution=d.get("attribution"))
        return out

    def count(self) -> int:
        return self.client.count(IMAGES_COLLECTION).count

    def all_image_ids(self) -> list[str]:
        ids, offset = [], None
        while True:
            pts, offset = self.client.scroll(IMAGES_COLLECTION, limit=1000, offset=offset,
                                             with_payload=True, with_vectors=False)
            ids.extend(p.payload["image_id"] for p in pts)
            if offset is None:
                return ids
