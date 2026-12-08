"""Unit tests for Mode 3: ChromaDB RAG Pipeline."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import chromadb
import pytest

from src.rag import ChromaRAGPipeline, chunk_text, run_interactive_rag


def _deterministic_vector(text: str) -> list[float]:
    """Build a small deterministic unit-like vector from domain keywords for cosine retrieval."""
    lowered = text.lower()
    return [
        float(lowered.count("pgbouncer") + lowered.count("pool") + lowered.count("max_client_conn")),
        float(lowered.count("payment") + lowered.count("checkout") + lowered.count("index")),
        float(lowered.count("kubernetes") + lowered.count("pod") + lowered.count("helm")),
        0.1,  # non-zero floor to avoid zero-vector cosine edge cases
    ]


class FakeRAGModels:
    """Fake client.models supporting embed_content and generate_content_stream."""

    def __init__(self, stream_chunks: list[str] | None = None) -> None:
        self.stream_chunks = stream_chunks or ["Grounded ", "answer [1]."]
        self.embed_calls: list[dict] = []
        self.generate_calls: list[dict] = []

    def embed_content(self, *, model: str, contents, config=None):
        self.embed_calls.append({"model": model, "contents": contents, "config": config})
        items = [contents] if isinstance(contents, str) else list(contents)
        embeddings = [SimpleNamespace(values=_deterministic_vector(item)) for item in items]
        return SimpleNamespace(embeddings=embeddings)

    def generate_content_stream(self, *, model: str, contents: str, config=None):
        self.generate_calls.append({"model": model, "contents": contents, "config": config})
        total_pieces = len(self.stream_chunks)
        for idx, piece in enumerate(self.stream_chunks):
            usage = (
                SimpleNamespace(
                    prompt_token_count=80,
                    candidates_token_count=12,
                    thoughts_token_count=0,
                    total_token_count=92,
                )
                if idx == total_pieces - 1
                else None
            )
            yield SimpleNamespace(text=piece, usage_metadata=usage)


class FakeRAGClient:
    """In-memory fake GenAI client for ChromaRAGPipeline tests."""

    def __init__(self, stream_chunks: list[str] | None = None) -> None:
        self.models = FakeRAGModels(stream_chunks=stream_chunks)


def test_chunk_text_splits_with_overlap_and_validates_bounds() -> None:
    text = ("Alpha beta gamma delta. " * 20).strip()
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30)

    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)
    assert chunk_text("   ") == []

    with pytest.raises(ValueError, match="positive"):
        chunk_text("hello", chunk_size=0)
    with pytest.raises(ValueError, match="chunk_overlap"):
        chunk_text("hello", chunk_size=50, chunk_overlap=50)


def test_rag_pipeline_ingests_retrieves_and_answers_with_chromadb(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "pgbouncer.md").write_text(
        "PgBouncer max_client_conn is set to 500 with default_pool_size 40.",
        encoding="utf-8",
    )
    (docs_dir / "payments.txt").write_text(
        "Checkout payment_intents needed a composite index to fix 504 timeouts.",
        encoding="utf-8",
    )
    (docs_dir / "empty.txt").write_text("   ", encoding="utf-8")

    client = FakeRAGClient(stream_chunks=["max_client_conn is 500 ", "per [1]."])
    chroma_client = chromadb.PersistentClient(path=str(tmp_path / "chroma_store"))
    pipeline = ChromaRAGPipeline(
        client=client,
        model="gemini-3.5-flash-lite",
        embedding_model="gemini-embedding-001",
        collection_name="test_rag_collection",
        chroma_client=chroma_client,
    )

    added = pipeline.ingest_path(docs_dir)
    assert added == 2
    assert pipeline.count() == 2

    # Idempotent upsert check: re-ingesting same directory keeps chunk count at 2
    assert pipeline.ingest_path(docs_dir) == 2
    assert pipeline.count() == 2

    sources = pipeline.list_sources()
    assert len(sources) == 2

    retrieved = pipeline.retrieve("What is PgBouncer max_client_conn?", top_k=1)
    assert len(retrieved) == 1
    assert "pgbouncer.md" in retrieved[0].source

    streamed: list[str] = []
    rag_answer = pipeline.ask(
        "What is PgBouncer max_client_conn?",
        top_k=2,
        on_chunk=streamed.append,
    )
    assert streamed == ["max_client_conn is 500 ", "per [1]."]
    assert rag_answer.answer == "max_client_conn is 500 per [1]."
    assert rag_answer.usage.total_tokens == 92
    assert "PgBouncer max_client_conn is set to 500" in client.models.generate_calls[0]["contents"]

    pipeline.clear()
    assert pipeline.count() == 0
    with pytest.raises(ValueError, match="empty"):
        pipeline.ask("Anything?")


def test_interactive_rag_repl_commands_and_query(tmp_path: Path) -> None:
    doc = tmp_path / "notes.txt"
    doc.write_text("Checkout latency dropped below 180ms after rollback.", encoding="utf-8")

    client = FakeRAGClient(stream_chunks=["Latency dropped below 180ms [1]."])
    pipeline = ChromaRAGPipeline(
        client=client,
        model="gemini-3.5-flash-lite",
        collection_name="test_repl_rag",
        chroma_client=chromadb.EphemeralClient(),
    )

    inputs = iter([f"/ingest {doc}", "/sources", "What happened after rollback?", "/clear", "/exit"])
    output = io.StringIO()

    run_interactive_rag(
        pipeline=pipeline,
        top_k=2,
        input_fn=lambda prompt: next(inputs),
        output_stream=output,
    )

    rendered = output.getvalue()
    assert "[Ingested 1 chunk(s); total indexed=1]" in rendered
    assert "[Indexed Sources (1 total chunks)]" in rendered
    assert "Answer: Latency dropped below 180ms [1]." in rendered
    assert "[Retrieved Sources]" in rendered
    assert "[Tokens] prompt=80, output=12, total=92" in rendered
    assert "[Cleared ChromaDB collection]" in rendered
