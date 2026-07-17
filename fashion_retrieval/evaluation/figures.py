"""Figures for the write-up."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from fashion_retrieval import config  # noqa: E402

_SYSTEM_LABELS = {"vanilla_clip": "Vanilla CLIP", "fashionclip_only": "FashionCLIP",
                  "full_pipeline": "Full pipeline"}


def result_grid(query: str, paths: list[str], dest: Path, cols: int = 5) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cols = max(1, cols)
    fig, axes = plt.subplots(1, cols, figsize=(3 * cols, 3.6))
    axes = [axes] if cols == 1 else list(axes)
    for i, ax in enumerate(axes):
        ax.axis("off")
        if i < len(paths):
            try:
                ax.imshow(Image.open(paths[i]).convert("RGB"))
                ax.set_title(f"#{i + 1}", fontsize=9)
            except Exception:
                ax.text(0.5, 0.5, "missing", ha="center", va="center")
    fig.suptitle(query, fontsize=11)
    fig.tight_layout()
    fig.savefig(dest, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return dest


def comparison_chart(results: dict, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = results["compositional"]
    names = [_SYSTEM_LABELS.get(r["system"], r["system"]) for r in rows]
    values = [r["accuracy"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=["#9aa0a6", "#5b8ff9", "#2fb37a"])
    ax.set_ylabel("Compositional accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Correct composition ranked in, swapped ranked out")
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(dest, dpi=130)
    plt.close(fig)
    return dest


def write_all(results: dict, records: dict) -> None:
    out = config.OUTPUTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    comparison_chart(results, out / "compositional_comparison.png")
    for i, (query, by_system) in enumerate(results["eval_queries"].items()):
        paths = [records[j].path for j in by_system.get("full_pipeline", []) if j in records]
        result_grid(query, paths, out / f"eval_query_{i + 1}.png")
    print(f"figures written to {out}")
