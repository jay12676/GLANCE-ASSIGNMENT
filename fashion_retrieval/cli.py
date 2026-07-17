"""Entry points: index, search, evaluate."""
from __future__ import annotations

import argparse
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fashion-retrieval",
                                description="Multimodal fashion & context retrieval")
    sub = p.add_subparsers(dest="command", required=True)

    idx = sub.add_parser("index", help="build the search index")
    idx.add_argument("--limit", type=int, default=None, help="index only the first N images")
    idx.add_argument("--no-captions", action="store_true", help="skip VLM captioning")
    idx.add_argument("--recreate", action="store_true", help="wipe and rebuild")

    s = sub.add_parser("search", help="search the index")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=5, help="results to return")
    s.add_argument("--no-llm", action="store_true", help="use the rule-based parser")
    s.add_argument("--explain", action="store_true", help="show score breakdown")

    ev = sub.add_parser("evaluate", help="run the benchmark")
    ev.add_argument("--figures", action="store_true", help="also write result grids")
    return p


def _llm_or_none(disabled: bool):
    if disabled:
        return None
    try:
        from fashion_retrieval.llm import OpenRouterLLM
        return OpenRouterLLM()
    except Exception as e:
        print(f"note: LLM parser unavailable ({e}); using rules", file=sys.stderr)
        return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "index":
        from fashion_retrieval.indexer.build import build_index
        n = build_index(limit=args.limit, use_captions=not args.no_captions,
                        recreate=args.recreate)
        print(f"indexed {n} images")
        return 0

    if args.command == "search":
        from fashion_retrieval.retriever.search import Retriever
        hits = Retriever(llm=_llm_or_none(args.no_llm)).search(args.query, top_k=args.k)
        if not hits:
            print("no results (is the index built?)")
            return 1
        print(f'\nQuery: "{args.query}"')
        print(f"Parsed by {hits[0].parsed.parser}: "
              f"garments={[(g.category, g.color) for g in hits[0].parsed.garments]} "
              f"scene={hits[0].parsed.scene} formality={hits[0].parsed.formality}\n")
        for rank, h in enumerate(hits, 1):
            print(f"{rank}. {h.score:.3f}  {h.path}")
            if args.explain:
                print(f"     recall={h.recall_score:.3f} bind={h.bind_score:.3f} "
                      f"scene={h.scene_label}")
                if h.caption:
                    print(f"     {h.caption}")
        return 0

    if args.command == "evaluate":
        from fashion_retrieval.evaluation.benchmark import run_benchmark
        run_benchmark(write_figures=args.figures)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
