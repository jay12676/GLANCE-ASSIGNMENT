"""The only module that talks to OpenRouter."""
from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

from fashion_retrieval import config


def load_env(path: Path | None = None) -> None:
    """Minimal .env loader; avoids a dependency and handles the BOM Windows adds."""
    p = path or (config.ROOT / ".env")
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class OpenRouterLLM:
    """Thin wrapper. `json()` is the only method callers need."""

    def __init__(self, api_key: str | None = None):
        load_env()
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not set (put it in .env)")
        from openai import OpenAI
        self.client = OpenAI(base_url=config.OPENROUTER_BASE_URL, api_key=key)

    def json(self, prompt: str, schema: dict, model: str | None = None,
             image_b64: str | None = None, attempts: int = 3) -> dict:
        """Ask for JSON matching `schema`, retrying transient upstream errors.

        OpenRouter intermittently returns finish_reason="error" with zero usage
        and a truncated body -- an upstream provider hiccup, not a bad prompt.
        Without a retry those blips fall through to the rule parser, silently
        degrading the primary path for a fault that a second call fixes.
        """
        content: list | str
        if image_b64:
            content = [{"type": "text", "text": prompt},
                       {"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}}]
        else:
            content = prompt

        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                resp = self.client.chat.completions.create(
                    model=model or config.PARSER_MODEL,
                    messages=[{"role": "user", "content": content}],
                    response_format={"type": "json_schema",
                                     "json_schema": {"name": "result", "strict": True,
                                                     "schema": schema}},
                    max_tokens=800,
                )
                choice = resp.choices[0]
                if choice.finish_reason == "error":
                    raise RuntimeError("upstream returned finish_reason=error")
                body = choice.message.content
                if not body:
                    raise RuntimeError("empty completion body")
                return json.loads(body)
            except Exception as exc:  # noqa: BLE001 -- retried, then re-raised
                last_error = exc
                if attempt < attempts - 1:
                    time.sleep(0.5 * 2 ** attempt)
        raise RuntimeError(f"OpenRouter JSON call failed after {attempts} attempts: "
                           f"{last_error}") from last_error


def encode_image(path: str | Path, max_side: int = 512) -> str:
    """Downscale then base64-encode. Full-size images waste tokens and money."""
    import io

    from PIL import Image
    img = Image.open(path).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()
