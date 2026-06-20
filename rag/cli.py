"""Command-line interface for the RAG team."""
from __future__ import annotations

import argparse
import json

from rag.pipeline import RagPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag.cli")
    sub = parser.add_subparsers(dest="command")

    ask = sub.add_parser("ask", help="Ask one legal question")
    ask.add_argument("question", help="Question to answer")
    ask.add_argument("--json", action="store_true", help="Print full JSON response")

    retrieve = sub.add_parser("retrieve", help="Show retrieved chunks only")
    retrieve.add_argument("question", help="Question to search for")
    retrieve.add_argument("-k", type=int, default=4, help="Number of sources")

    sub.add_parser("index", help="Build or warm the vector index")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    pipeline = RagPipeline()

    if args.command == "index":
        print(f"index ready: {len(pipeline.chunks)} chunks")
        return

    if args.command == "retrieve":
        rows = pipeline.retrieve(args.question, k=args.k)
        for i, row in enumerate(rows, 1):
            print(f"[{i}] {row['source']} score={row['score']:.4f}")
            print(row["text"][:300].strip())
            print()
        return

    if args.command == "ask":
        response = pipeline.answer(args.question)
        if args.json:
            print(response.model_dump_json(indent=2))
            return
        print(response.answer)
        print()
        print("Citations:")
        for i, citation in enumerate(response.citations, 1):
            print(f"[{i}] {citation.source}")
        print(
            f"\nTokens: prompt={response.tokens.prompt_tokens}, "
            f"completion={response.tokens.completion_tokens}, "
            f"total={response.tokens.total_tokens}"
        )
        print(f"Latency: {response.latency_ms:.1f} ms")


if __name__ == "__main__":
    main()
