"""Mode 3: Retrieval-Augmented Generation (RAG) pipeline backed by ChromaDB and Gemini."""

from __future__ import annotations

import hashlib
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, TextIO

import chromadb
from google.genai import types

from src.schemas import TokenUsage

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".log", ".json", ".csv", ".py"}
DEFAULT_COLLECTION_NAME = "day1_rag_docs"

RAG_SYSTEM_INSTRUCTION = (
    "You are a precise Retrieval-Augmented Generation (RAG) assistant. "
    "Answer the user's question strictly using the provided retrieved context snippets. "
    "Cite supporting snippets inline like [1], [2]. If the context does not contain "
    "enough information to answer, clearly state what is missing without inventing facts."
)


@dataclass(frozen=True)
class RetrievedChunk:
    """A single document chunk retrieved from ChromaDB."""

    chunk_id: str
    text: str
    source: str
    chunk_index: int
    distance: float | None = None


@dataclass(frozen=True)
class RAGAnswer:
    """Grounded answer paired with retrieved citations and token usage."""

    answer: str
    citations: list[RetrievedChunk]
    usage: TokenUsage


def chunk_text(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[str]:
    """Split text into overlapping chunks, snapping near natural boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            window = cleaned[start:end]
            split_at = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind(" "),
            )
            if split_at > chunk_size // 3:
                end = start + split_at + 1

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


class GeminiEmbedder:
    """Generates document and query embeddings using the Google GenAI SDK."""

    def __init__(
        self,
        client: Any,
        model: str = "gemini-embedding-001",
        batch_size: int = 50,
    ) -> None:
        self._client = client
        self._model = model
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document chunks using RETRIEVAL_DOCUMENT task type."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        for idx in range(0, len(texts), self._batch_size):
            batch = texts[idx : idx + self._batch_size]
            response = self._client.models.embed_content(
                model=self._model,
                contents=batch,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            for embedding in response.embeddings:
                vectors.append(list(embedding.values))
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query using RETRIEVAL_QUERY task type."""
        response = self._client.models.embed_content(
            model=self._model,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return list(response.embeddings[0].values)


class ChromaRAGPipeline:
    """End-to-end ingestion, ChromaDB vector retrieval, and grounded Gemini generation."""

    def __init__(
        self,
        client: Any,
        model: str,
        embedding_model: str = "gemini-embedding-001",
        persist_dir: Path | str = ".chroma_db",
        collection_name: str = DEFAULT_COLLECTION_NAME,
        temperature: float = 0.2,
        chroma_client: Any | None = None,
        embedder: Any | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._temperature = temperature
        self._collection_name = collection_name
        self._embedder = embedder or GeminiEmbedder(client=client, model=embedding_model)
        self._chroma_client = chroma_client or chromadb.PersistentClient(
            path=str(persist_dir)
        )
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> Any:
        return self._chroma_client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return the number of indexed chunks stored in ChromaDB."""
        return int(self._collection.count())

    def clear(self) -> None:
        """Delete and recreate the ChromaDB collection."""
        self._chroma_client.delete_collection(name=self._collection_name)
        self._collection = self._get_or_create_collection()
        logger.info("Cleared ChromaDB collection '%s'.", self._collection_name)

    def list_sources(self) -> dict[str, int]:
        """Return a mapping of indexed source names to their chunk counts."""
        total = self.count()
        if total == 0:
            return {}
        data = self._collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in data.get("metadatas") or []:
            src = (meta or {}).get("source", "unknown")
            counts[src] = counts.get(src, 0) + 1
        return counts

    def ingest_text(
        self,
        text: str,
        source: str = "inline",
        chunk_size: int = 800,
        chunk_overlap: int = 150,
    ) -> int:
        """Chunk raw text, generate Gemini embeddings, and upsert into ChromaDB."""
        chunks = chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        if not chunks:
            raise ValueError(f"No non-empty content to ingest from '{source}'.")

        source_digest = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
        ids = [f"{source_digest}_chunk_{i}" for i in range(len(chunks))]
        metadatas = [
            {"source": source, "chunk_index": i}
            for i in range(len(chunks))
        ]
        embeddings = self._embedder.embed_documents(chunks)

        self._collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info("Indexed %d chunks from '%s' into ChromaDB.", len(chunks), source)
        return len(chunks)

    def ingest_path(
        self,
        path: Path | str,
        chunk_size: int = 800,
        chunk_overlap: int = 150,
        extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
    ) -> int:
        """Ingest a single text file or all supported files inside a directory."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"Path not found for ingestion: {target}")

        allowed = {ext.lower() for ext in extensions}
        if target.is_file():
            files = [target]
        else:
            files = sorted(
                p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in allowed
            )

        if not files:
            raise ValueError(f"No supported document files found in: {target}")

        total_chunks = 0
        for file_path in files:
            content = file_path.read_text(encoding="utf-8")
            if not content.strip():
                logger.warning("Skipping empty file: %s", file_path)
                continue
            total_chunks += self.ingest_text(
                content,
                source=str(file_path),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        if total_chunks == 0:
            raise ValueError(f"All files in '{target}' were empty.")
        return total_chunks

    def retrieve(self, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Retrieve the top-k most relevant chunks from ChromaDB for a query."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        available = self.count()
        if available == 0:
            return []

        query_embedding = self._embedder.embed_query(cleaned_query)
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, available),
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
            meta = meta or {}
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(doc),
                    source=str(meta.get("source", "unknown")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    distance=float(dist) if dist is not None else None,
                )
            )
        return retrieved

    def ask(
        self,
        query: str,
        top_k: int = 4,
        on_chunk: Callable[[str], None] | None = None,
        on_complete: Callable[[], None] | None = None,
    ) -> RAGAnswer:
        """Retrieve relevant context from ChromaDB and stream a grounded Gemini answer."""
        citations = self.retrieve(query, top_k=top_k)
        if not citations:
            raise ValueError(
                "ChromaDB knowledge base is empty. Ingest documents first with --ingest or /ingest."
            )

        context_blocks = [
            f"[{idx}] (source: {chunk.source}, chunk: {chunk.chunk_index})\n{chunk.text}"
            for idx, chunk in enumerate(citations, start=1)
        ]
        prompt = (
            "Retrieved Context:\n"
            + "\n\n---\n\n".join(context_blocks)
            + f"\n\nUser Question: {query.strip()}"
        )

        config = types.GenerateContentConfig(
            system_instruction=RAG_SYSTEM_INSTRUCTION,
            temperature=self._temperature,
        )

        pieces: list[str] = []
        usage = TokenUsage()

        for chunk in self._client.models.generate_content_stream(
            model=self._model,
            contents=prompt,
            config=config,
        ):
            text = getattr(chunk, "text", None)
            if text:
                pieces.append(text)
                if on_chunk is not None:
                    on_chunk(text)

            metadata = getattr(chunk, "usage_metadata", None)
            if metadata is not None:
                usage = TokenUsage.from_usage_metadata(metadata)

        if on_complete is not None:
            on_complete()

        logger.info("RAG query usage -> %s", usage.format_line())
        return RAGAnswer(
            answer="".join(pieces),
            citations=citations,
            usage=usage,
        )


def format_citations(citations: list[RetrievedChunk]) -> str:
    """Format retrieved ChromaDB chunks for CLI display."""
    lines = ["[Retrieved Sources]"]
    for idx, chunk in enumerate(citations, start=1):
        score = f"distance={chunk.distance:.4f}" if chunk.distance is not None else "distance=n/a"
        lines.append(f"  [{idx}] {chunk.source} (chunk #{chunk.chunk_index}, {score})")
    return "\n".join(lines)


def run_interactive_rag(
    pipeline: ChromaRAGPipeline,
    top_k: int = 4,
    input_fn: Callable[[str], str] = input,
    output_stream: TextIO = sys.stdout,
) -> None:
    """Run an interactive RAG assistant loop backed by ChromaDB."""
    output_stream.write(
        "\n=== Mode 3: ChromaDB RAG Assistant ===\n"
        f"Indexed chunks: {pipeline.count()}\n"
        "Commands: /ingest <path>, /sources, /clear, /help, /exit\n\n"
    )
    output_stream.flush()

    while True:
        try:
            user_input = input_fn("Ask: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_stream.write("\nExiting RAG assistant.\n")
            output_stream.flush()
            break

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"/exit", "/quit", "exit", "quit"}:
            output_stream.write("Goodbye!\n")
            output_stream.flush()
            break

        if lowered == "/help":
            output_stream.write(
                "Available commands:\n"
                "  /ingest <path>  Chunk, embed, and upsert a file or directory into ChromaDB\n"
                "  /sources        List indexed document sources and chunk counts\n"
                "  /clear          Clear all chunks from the ChromaDB collection\n"
                "  /exit           Quit the RAG assistant\n\n"
            )
            output_stream.flush()
            continue

        if lowered == "/sources":
            sources = pipeline.list_sources()
            if not sources:
                output_stream.write("[Knowledge base is empty]\n\n")
            else:
                output_stream.write(f"[Indexed Sources ({pipeline.count()} total chunks)]\n")
                for src, cnt in sorted(sources.items()):
                    output_stream.write(f"  - {src}: {cnt} chunk(s)\n")
                output_stream.write("\n")
            output_stream.flush()
            continue

        if lowered == "/clear":
            pipeline.clear()
            output_stream.write("[Cleared ChromaDB collection]\n\n")
            output_stream.flush()
            continue

        if lowered.startswith("/ingest"):
            raw_path = user_input[len("/ingest") :].strip().strip('"').strip("'")
            if not raw_path:
                output_stream.write("Usage: /ingest <file_or_directory_path>\n\n")
                output_stream.flush()
                continue
            try:
                added = pipeline.ingest_path(raw_path)
                output_stream.write(
                    f"[Ingested {added} chunk(s); total indexed={pipeline.count()}]\n\n"
                )
            except Exception as exc:
                output_stream.write(f"[Ingest Error] {exc}\n\n")
            output_stream.flush()
            continue

        output_stream.write("Answer: ")
        output_stream.flush()

        def _stream_chunk(piece: str) -> None:
            output_stream.write(piece)
            output_stream.flush()

        def _finish_stream() -> None:
            output_stream.write("\n")
            output_stream.flush()

        try:
            result = pipeline.ask(
                user_input,
                top_k=top_k,
                on_chunk=_stream_chunk,
                on_complete=_finish_stream,
            )
        except Exception as exc:
            output_stream.write(f"\n[Error] {exc}\n\n")
            output_stream.flush()
            continue

        output_stream.write(format_citations(result.citations) + "\n")
        output_stream.write(f"[Tokens] {result.usage.format_line()}\n\n")
        output_stream.flush()
