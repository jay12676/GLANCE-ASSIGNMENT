"""VLM captions, cached on disk.

Captions are an auxiliary signal, not the index: whatever a captioner omits
would be permanently unsearchable, which is why retrieval runs on region
embeddings instead. The cache exists because captioning is the only part of
indexing that costs money.
"""
from __future__ import annotations

import json
from pathlib import Path

from fashion_retrieval import config
from fashion_retrieval.llm import encode_image

_SCHEMA = {
    "type": "object",
    "properties": {"caption": {"type": "string"}},
    "required": ["caption"],
    "additionalProperties": False,
}

_PROMPT = ("Describe this photo for a fashion search index in one sentence. "
           "State each visible garment, its colour, and the setting. "
           "Bind each colour to its own garment. Do not speculate beyond what is visible.")


def caption_image(path: Path, llm, model: str | None = None) -> str | None:
    try:
        out = llm.json(_PROMPT, _SCHEMA, model=model or config.CAPTION_MODEL,
                       image_b64=encode_image(path))
        return str(out["caption"]).strip()
    except Exception:
        return None


class CaptionCache:
    def __init__(self, path: Path | None = None):
        self.path = path or (config.CACHE / "captions.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, str] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def get_or_caption(self, image_id: str, path: Path, llm,
                       model: str | None = None) -> str | None:
        if image_id in self.data:
            return self.data[image_id]
        cap = caption_image(path, llm, model)
        if cap is not None:
            self.data[image_id] = cap
            self.flush()
        return cap

    def flush(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
