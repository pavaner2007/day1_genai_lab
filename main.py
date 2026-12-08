"""CLI entrypoint for the Day 1 GenAI Lab application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from src.analyzer import DocumentAnalyzer
from src.assistant import DEFAULT_SYSTEM_INSTRUCTION, StreamingAssistant, run_interactive_chat
from src.config import ConfigurationError, configure_logging, create_client, load_config
from src.rag import (
    DEFAULT_COLLECTION_NAME,
    ChromaRAGPipeline,
    format_citations,
    run_interactive_rag,
)


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="day1_genai_lab",
        description="Day 1 GenAI Lab: Multi-Turn Streaming Assistant & Structured Document Analyzer",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to a .env file (defaults to .env in working directory).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )

    subparsers = parser.add_subparsers(dest="mode", help="Application mode to run.")

    chat_parser = subparsers.add_parser(
        "chat",
        help="Mode 1: Multi-Turn Streaming Assistant with token usage logging.",
    )
    chat_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the Gemini model name (defaults to GEMINI_MODEL or gemini-3.5-flash-lite).",
    )
    chat_parser.add_argument(
        "--system",
        type=str,
        default=DEFAULT_SYSTEM_INSTRUCTION,
        help="Custom system instruction for the assistant.",
    )
    chat_parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional sampling temperature (e.g., 0.7).",
    )

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Mode 2: Schema-Validated JSON Document Analyzer.",
    )
    source_group = analyze_parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Path to a UTF-8 text file to analyze.",
    )
    source_group.add_argument(
        "--text",
        type=str,
        default=None,
        help="Raw document text to analyze directly.",
    )
    analyze_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the validated JSON output.",
    )
    analyze_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the Gemini model name (defaults to GEMINI_MODEL or gemini-3.5-flash-lite).",
    )
    analyze_parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Sampling temperature for extraction (default: 0.1).",
    )

    rag_parser = subparsers.add_parser(
        "rag",
        help="Mode 3: ChromaDB Retrieval-Augmented Generation (RAG) Assistant.",
    )
    rag_parser.add_argument(
        "--ingest",
        type=Path,
        action="append",
        default=None,
        help="File or directory path to chunk, embed, and index into ChromaDB (repeatable).",
    )
    rag_parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Run a single grounded RAG query and exit (omit for interactive REPL).",
    )
    rag_parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of top matching chunks to retrieve from ChromaDB (default: 4).",
    )
    rag_parser.add_argument(
        "--db-dir",
        type=Path,
        default=None,
        help="ChromaDB persistence directory (defaults to CHROMA_DB_DIR or .chroma_db).",
    )
    rag_parser.add_argument(
        "--collection",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help=f"ChromaDB collection name (default: {DEFAULT_COLLECTION_NAME}).",
    )
    rag_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override the Gemini generation model (defaults to GEMINI_MODEL or gemini-3.5-flash-lite).",
    )
    rag_parser.add_argument(
        "--embedding-model",
        type=str,
        default=None,
        help="Override the Gemini embedding model (defaults to GEMINI_EMBEDDING_MODEL or gemini-embedding-001).",
    )
    rag_parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature for grounded answer generation (default: 0.2).",
    )

    return parser


def _read_interactive_document() -> str:
    """Read raw multi-line document text from stdin or interactive prompt."""
    if not sys.stdin.isatty():
        return sys.stdin.read()

    print("\n=== Mode 2: Schema-Validated JSON Analyzer ===")
    print("Paste your document text below. Enter a single line 'END' (or Ctrl+Z/Ctrl+D) to analyze:\n")
    lines: list[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines)


def _run_chat_mode(
    client: object,
    model: str,
    system_instruction: str = DEFAULT_SYSTEM_INSTRUCTION,
    temperature: float | None = None,
) -> int:
    assistant = StreamingAssistant(
        client=client,
        model=model,
        system_instruction=system_instruction,
        temperature=temperature,
    )
    run_interactive_chat(assistant)
    return 0


def _run_analyze_mode(
    client: object,
    model: str,
    file_path: Path | None = None,
    raw_text: str | None = None,
    output_path: Path | None = None,
    temperature: float = 0.1,
) -> int:
    analyzer = DocumentAnalyzer(client=client, model=model, temperature=temperature)

    if file_path is not None:
        result = analyzer.analyze_file(file_path)
    elif raw_text is not None:
        result = analyzer.analyze_text(raw_text)
    else:
        interactive_text = _read_interactive_document()
        result = analyzer.analyze_text(interactive_text)

    formatted_json = result.analysis.model_dump_json(indent=2)
    print(formatted_json)
    print(f"\n[Tokens] {result.usage.format_line()}", file=sys.stderr)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(formatted_json + "\n", encoding="utf-8")
        print(f"Saved validated JSON to {output_path}", file=sys.stderr)

    return 0


def _run_rag_mode(
    client: object,
    model: str,
    embedding_model: str,
    persist_dir: Path | str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    ingest_paths: list[Path] | None = None,
    query: str | None = None,
    top_k: int = 4,
    temperature: float = 0.2,
) -> int:
    pipeline = ChromaRAGPipeline(
        client=client,
        model=model,
        embedding_model=embedding_model,
        persist_dir=persist_dir,
        collection_name=collection_name,
        temperature=temperature,
    )

    if ingest_paths:
        for path in ingest_paths:
            added = pipeline.ingest_path(path)
            print(
                f"Ingested {added} chunk(s) from {path} (total indexed={pipeline.count()})",
                file=sys.stderr,
            )

    if query is not None:
        print("Answer: ", end="", flush=True)
        result = pipeline.ask(
            query,
            top_k=top_k,
            on_chunk=lambda piece: print(piece, end="", flush=True),
            on_complete=lambda: print("", flush=True),
        )
        print(format_citations(result.citations))
        print(f"[Tokens] {result.usage.format_line()}", file=sys.stderr)
        return 0

    if ingest_paths and not sys.stdin.isatty():
        return 0

    run_interactive_rag(pipeline=pipeline, top_k=top_k)
    return 0


def _run_interactive_menu(
    client: object,
    default_model: str,
    default_embedding_model: str,
    default_chroma_dir: str,
) -> int:
    """Prompt the user to choose Mode 1, Mode 2, or Mode 3 when launched without subcommands."""
    print("\nDay 1 GenAI Lab CLI")
    print("  1. Mode 1 — Multi-Turn Streaming Assistant")
    print("  2. Mode 2 — Schema-Validated JSON Analyzer")
    print("  3. Mode 3 — ChromaDB RAG Assistant")
    print("  4. Exit")

    try:
        choice = input("\nSelect mode (1/2/3/4): ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        return 0

    if choice == "1":
        return _run_chat_mode(client=client, model=default_model)
    if choice == "2":
        path_or_blank = input("Enter file path (or press Enter to paste text): ").strip()
        file_path = Path(path_or_blank) if path_or_blank else None
        return _run_analyze_mode(client=client, model=default_model, file_path=file_path)
    if choice == "3":
        ingest_input = input(
            "Enter file/directory path to ingest (or press Enter to query existing index): "
        ).strip()
        ingest_paths = [Path(ingest_input)] if ingest_input else None
        return _run_rag_mode(
            client=client,
            model=default_model,
            embedding_model=default_embedding_model,
            persist_dir=default_chroma_dir,
            ingest_paths=ingest_paths,
        )
    if choice == "4":
        return 0

    print(f"Invalid selection: {choice}", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(env_path=args.env_file)
        configure_logging("DEBUG" if args.verbose else config.log_level)
        client = create_client(config)

        if args.mode == "chat":
            model = args.model or config.model
            return _run_chat_mode(
                client=client,
                model=model,
                system_instruction=args.system,
                temperature=args.temperature,
            )

        if args.mode == "analyze":
            model = args.model or config.model
            return _run_analyze_mode(
                client=client,
                model=model,
                file_path=args.file,
                raw_text=args.text,
                output_path=args.output,
                temperature=args.temperature,
            )

        if args.mode == "rag":
            return _run_rag_mode(
                client=client,
                model=args.model or config.model,
                embedding_model=args.embedding_model or config.embedding_model,
                persist_dir=args.db_dir or config.chroma_dir,
                collection_name=args.collection,
                ingest_paths=args.ingest,
                query=args.query,
                top_k=args.top_k,
                temperature=args.temperature,
            )

        return _run_interactive_menu(
            client=client,
            default_model=config.model,
            default_embedding_model=config.embedding_model,
            default_chroma_dir=config.chroma_dir,
        )

    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        print(f"Input/Validation error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
