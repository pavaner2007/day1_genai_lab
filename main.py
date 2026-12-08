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


def _run_interactive_menu(client: object, default_model: str) -> int:
    """Prompt the user to choose Mode 1 or Mode 2 when launched without subcommands."""
    print("\nDay 1 GenAI Lab CLI")
    print("  1. Mode 1 — Multi-Turn Streaming Assistant")
    print("  2. Mode 2 — Schema-Validated JSON Analyzer")
    print("  3. Exit")

    try:
        choice = input("\nSelect mode (1/2/3): ").strip()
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

        return _run_interactive_menu(client=client, default_model=config.model)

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
