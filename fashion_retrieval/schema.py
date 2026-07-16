"""Data contracts shared by the indexer, retriever, and evaluation."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass(eq=True)
class Region:
    """One garment region detected in an image."""
    category: str
    color: Optional[str]
    color_confidence: float
    embedding: list[float]
    bbox: tuple[int, int, int, int]  # x, y, w, h
    area_frac: float

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bbox"] = list(self.bbox)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Region":
        d = dict(d)
        d["bbox"] = tuple(d["bbox"])
        return cls(**d)


@dataclass
class ImageRecord:
    """Everything the indexer knows about one image."""
    image_id: str
    path: str
    source: str  # "fashionpedia" | "openverse"
    regions: list[Region]
    scene_embedding: list[float]
    global_embedding: list[float]
    scene_label: Optional[str]
    formality: Optional[float]
    caption: Optional[str]
    attribution: Optional[dict] = None  # license/creator for CC images


@dataclass
class GarmentSlot:
    """A garment the query asks for, optionally constrained to a color."""
    category: str
    color: Optional[str] = None


@dataclass
class ParsedQuery:
    """Structured form of a natural-language query."""
    raw: str
    garments: list[GarmentSlot] = field(default_factory=list)
    scene: Optional[str] = None
    formality: Optional[float] = None
    parser: str = "none"  # "llm" | "rules"
