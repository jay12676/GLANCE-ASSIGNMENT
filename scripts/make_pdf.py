"""Render docs/writeup.md to a PDF via headless Chrome.

Images are inlined as base64 data URIs so the HTML is self-contained and
Chrome does not need filesystem access to resolve them.
"""
from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "writeup.md"
FIGURES = ROOT / "outputs" / "figures"
OUT_PDF = ROOT / "outputs" / "Fashion_Retrieval_Writeup.pdf"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.5pt;
       line-height: 1.5; color: #1a1a1a; max-width: 100%; }
h1 { font-size: 20pt; margin: 0 0 2pt 0; border-bottom: 2px solid #222;
     padding-bottom: 6pt; }
h2 { font-size: 14pt; margin: 20pt 0 6pt 0; color: #111;
     border-bottom: 1px solid #ccc; padding-bottom: 3pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt 0; color: #333; page-break-after: avoid; }
p { margin: 0 0 8pt 0; text-align: justify; }
code { font-family: 'Consolas', monospace; font-size: 9pt;
       background: #f4f4f4; padding: 1px 3px; border-radius: 2px; }
pre { background: #f7f7f7; border: 1px solid #ddd; border-radius: 3px;
      padding: 8pt; font-size: 7.8pt; line-height: 1.35; overflow-x: auto;
      page-break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 7.8pt; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 12pt 0;
        font-size: 9.5pt; page-break-inside: avoid; }
th { background: #eee; text-align: left; padding: 5pt 7pt;
     border: 1px solid #bbb; font-family: Helvetica, Arial, sans-serif; }
td { padding: 4pt 7pt; border: 1px solid #ddd; }
tr:nth-child(even) td { background: #fafafa; }
blockquote { margin: 10pt 0; padding: 7pt 11pt; background: #fff8e6;
             border-left: 3px solid #d9a300; font-size: 10pt; }
blockquote p { margin: 0; }
hr { border: none; border-top: 1px solid #ddd; margin: 16pt 0; }
figure { margin: 12pt 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; border: 1px solid #ddd; }
figcaption { font-size: 8.5pt; color: #666; margin-top: 4pt;
             font-family: Helvetica, Arial, sans-serif; }
a { color: #0645ad; text-decoration: none; }
.subtitle { color: #555; font-size: 10pt; margin-bottom: 14pt; }
"""


def data_uri(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def figure_block(filename: str, caption: str) -> str:
    p = FIGURES / filename
    if not p.exists():
        return ""
    return (f'<figure><img src="{data_uri(p)}" alt="{caption}">'
            f"<figcaption>{caption}</figcaption></figure>")


def build_html() -> str:
    text = SRC.read_text(encoding="utf-8")
    html = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])

    # Drop the repo/title lines from the body; they become the header block.
    html = html.replace("<h1>Multimodal Fashion &amp; Context Retrieval</h1>", "", 1)

    # Put the comparison chart directly under the compositional results table --
    # the number and its picture belong on the same page.
    chart = figure_block("compositional_comparison.png",
                         "Compositional accuracy: correct phrasing ranked in, swapped ranked out.")
    marker = "<p>That is 10.3× vanilla CLIP and 3.1× FashionCLIP on its own.</p>"
    if marker in html and chart:
        html = html.replace(marker, marker + chart, 1)

    grids = "".join(
        figure_block(f"eval_query_{i}.png", cap)
        for i, cap in enumerate([
            "Query 1: “A person in a bright yellow raincoat.” Top-5, full pipeline.",
            "Query 2: “Professional business attire inside a modern office.”",
            "Query 3: “Someone wearing a blue shirt sitting on a park bench.”",
            "Query 4: “Casual weekend outfit for a city walk.”",
            "Query 5: “A red tie and a white shirt in a formal setting.” The corpus "
            "contains 2 tie regions and no red ones.",
        ], start=1))

    appendix = ("<h2>Appendix: top-5 results for the five graded queries</h2>"
                "<p>Retrieved by the full pipeline over the 1,455-image corpus.</p>" + grids)

    header = ("<h1>Multimodal Fashion &amp; Context Retrieval</h1>"
              '<div class="subtitle">Glance ML Internship Assignment · Jayant Kothari</div>')

    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<style>{CSS}</style></head><body>{header}{html}{appendix}</body></html>")


def main() -> int:
    chrome = next((c for c in CHROME_CANDIDATES if Path(c).exists()), None)
    if not chrome:
        print("no Chrome/Edge found", file=sys.stderr)
        return 1

    tmp_html = ROOT / "outputs" / "_writeup.html"
    tmp_html.parent.mkdir(parents=True, exist_ok=True)
    tmp_html.write_text(build_html(), encoding="utf-8")

    OUT_PDF.unlink(missing_ok=True)
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox",
                    "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}",
                    tmp_html.as_uri()], check=True, capture_output=True, timeout=180)

    if not OUT_PDF.exists():
        print("Chrome produced no PDF", file=sys.stderr)
        return 1
    tmp_html.unlink(missing_ok=True)
    print(f"wrote {OUT_PDF}  ({OUT_PDF.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
