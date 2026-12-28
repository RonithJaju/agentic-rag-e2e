"""Exported chunk validation and batched hybrid indexing into Qdrant."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

from agentic_rag_e2e.embeddings import HybridEmbedder
from agentic_rag_e2e.ingestion.chunking.chonk import Chunk
from agentic_rag_e2e.qdrant_store import (
    DEFAULT_COLLECTION,
    build_point,
    create_qdrant_client,
    ensure_collection,
    load_qdrant_settings,
    upsert_points,
)

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 32
_LEGACY_HASH_ID_RE = re.compile(r"^[0-9a-f]{24}$", re.IGNORECASE)


@dataclass(frozen=True)
class IndexingReport:
    """Summary metrics for an indexing run."""

    collection_name: str
    collection_created: bool
    documents_processed: int
    empty_documents: int
    chunks_acknowledged: int
    failed_batches: int
    elapsed_s: float


class IndexingError(RuntimeError):
    """Raised when indexing fails after validating or writing zero or more batches."""

    def __init__(self, message: str, *, chunks_acknowledged: int = 0) -> None:
        super().__init__(message)
        self.chunks_acknowledged = chunks_acknowledged


def _validate_chunk_id(value: Any, path: Path, record_index: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"{path} record[{record_index}]: 'chunk_id' must be a non-empty UUIDv5 string."
        )
    if _LEGACY_HASH_ID_RE.match(value):
        raise ValueError(
            f"{path} record[{record_index}]: legacy 24-character hash 'chunk_id' detected. "
            "Regenerate chunk exports with the current ingestion CLI instead of converting IDs."
        )
    try:
        parsed = UUID(value)
    except ValueError as exc:
        raise ValueError(
            f"{path} record[{record_index}]: 'chunk_id' is not a valid UUIDv5 string."
        ) from exc
    if parsed.version != 5 or str(parsed) != value.lower():
        raise ValueError(
            f"{path} record[{record_index}]: 'chunk_id' must be a canonical UUIDv5 string "
            f"(got version {parsed.version})."
        )
    return value


def _validate_offset(value: Any, field_name: str, path: Path, record_index: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(  # noqa: TRY004
            f"{path} record[{record_index}]: {field_name!r} must be an integer."
        )
    if value < 0:
        raise ValueError(
            f"{path} record[{record_index}]: {field_name!r} must be non-negative."
        )
    return value


def load_chunks_from_file(path: Path) -> list[Chunk]:
    """Read and validate one *.chunks.json export file."""
    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: failed to parse chunk export JSON: {exc}") from exc

    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON array of chunk records.")  # noqa: TRY004

    chunks: list[Chunk] = []
    for index, record in enumerate(data):
        if not isinstance(record, dict):
            raise ValueError(f"{path} record[{index}]: expected a JSON object.")  # noqa: TRY004

        chunk_id = _validate_chunk_id(record.get("chunk_id"), path, index)

        content = record.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                f"{path} record[{index}]: 'content' must be a nonblank string."
            )

        metadata = record.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(  # noqa: TRY004
                f"{path} record[{index}]: 'metadata' must be a JSON object."
            )

        start_index = _validate_offset(
            record.get("start_index"), "start_index", path, index
        )
        end_index = _validate_offset(record.get("end_index"), "end_index", path, index)
        if end_index < start_index:
            raise ValueError(
                f"{path} record[{index}]: 'end_index' ({end_index}) cannot be less than "
                f"'start_index' ({start_index})."
            )

        chunks.append(
            Chunk(
                content=content,
                metadata=metadata,
                chunk_id=chunk_id,
                start_index=start_index,
                end_index=end_index,
            )
        )

    return chunks


def list_chunk_files(input_dir: str | Path) -> list[Path]:
    """Return sorted *.chunks.json files directly inside input_dir."""
    directory = Path(input_dir).expanduser()
    if not directory.exists():
        raise FileNotFoundError(f"Input directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory: {directory}")

    files = sorted(
        (p for p in directory.iterdir() if p.is_file() and p.name.endswith(".chunks.json")),
        key=lambda p: p.name.lower(),
    )
    if not files:
        raise FileNotFoundError(
            f"No '*.chunks.json' files found in {directory}. "
            "Export chunks first with: agentic-rag-e2e <docs_dir> --output-dir <chunks_dir>"
        )
    return files


def _iter_batches(items: Iterable[Chunk], batch_size: int) -> Iterator[list[Chunk]]:
    batch: list[Chunk] = []
    for item in items:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def index_chunks(
    chunks: Iterable[Chunk],
    embedder: HybridEmbedder,
    client: QdrantClient,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    ensure_schema: bool = True,
) -> IndexingReport:
    """Embed and upsert an iterable of Chunk objects into Qdrant in bounded batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    start_time = time.perf_counter()
    collection_created = False
    if ensure_schema:
        collection_created = ensure_collection(
            client,
            collection_name,
            dense_dimension=embedder.dense_dimension,
        )

    chunks_acknowledged = 0
    failed_batches = 0

    for batch in _iter_batches(chunks, batch_size):
        try:
            texts = [c.content for c in batch]
            vectors = embedder.embed_documents(texts)
            if len(vectors) != len(batch):
                raise ValueError(
                    f"Embedding count mismatch: got {len(vectors)} vectors for {len(batch)} chunks"
                )
            points = [
                build_point(chunk, vec.dense, vec.sparse)
                for chunk, vec in zip(batch, vectors, strict=True)
            ]
            chunks_acknowledged += upsert_points(client, collection_name, points)
        except Exception as exc:
            failed_batches += 1
            prior_note = (
                f" Earlier batches already saved ({chunks_acknowledged} chunks acknowledged)."
                if chunks_acknowledged > 0
                else " No chunks were saved."
            )
            raise IndexingError(
                f"Batch indexing failed ({type(exc).__name__}: {exc}).{prior_note}",
                chunks_acknowledged=chunks_acknowledged,
            ) from exc

    if chunks_acknowledged == 0:
        raise ValueError("No usable chunks were provided for indexing.")

    elapsed_s = time.perf_counter() - start_time
    return IndexingReport(
        collection_name=collection_name,
        collection_created=collection_created,
        documents_processed=0,
        empty_documents=0,
        chunks_acknowledged=chunks_acknowledged,
        failed_batches=failed_batches,
        elapsed_s=elapsed_s,
    )


def index_directory(
    input_dir: str | Path,
    embedder: HybridEmbedder,
    client: QdrantClient,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> IndexingReport:
    """Validate and index *.chunks.json exports one file at a time."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    files = list_chunk_files(input_dir)
    start_time = time.perf_counter()
    collection_created = ensure_collection(
        client,
        collection_name,
        dense_dimension=embedder.dense_dimension,
    )

    documents_processed = 0
    empty_documents = 0
    chunks_acknowledged = 0

    def stream_chunks() -> Iterator[Chunk]:
        nonlocal documents_processed, empty_documents
        for path in files:
            file_chunks = load_chunks_from_file(path)
            documents_processed += 1
            if not file_chunks:
                empty_documents += 1
                logger.info("Document exported with zero chunks: %s", path.name)
                continue
            yield from file_chunks

    report = index_chunks(
        stream_chunks(),
        embedder=embedder,
        client=client,
        collection_name=collection_name,
        batch_size=batch_size,
        ensure_schema=False,
    )
    chunks_acknowledged = report.chunks_acknowledged
    elapsed_s = time.perf_counter() - start_time

    return IndexingReport(
        collection_name=collection_name,
        collection_created=collection_created,
        documents_processed=documents_processed,
        empty_documents=empty_documents,
        chunks_acknowledged=chunks_acknowledged,
        failed_batches=report.failed_batches,
        elapsed_s=elapsed_s,
    )


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return value


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for rag-index."""
    parser = argparse.ArgumentParser(
        description=(
            "Embed exported *.chunks.json files locally and upsert hybrid "
            "dense+sparse vectors into Qdrant."
        ),
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing exported *.chunks.json files.",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of chunks per Qdrant upload batch (default: 32).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        settings = load_qdrant_settings()
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        sys.exit(1)

    client = create_qdrant_client(settings)
    try:
        embedder = HybridEmbedder(show_progress_bar=False)
        report = index_directory(
            args.input_dir,
            embedder=embedder,
            client=client,
            collection_name=settings.collection_name,
            batch_size=args.batch_size,
        )
    except IndexingError as exc:
        logger.error("Indexing failed: %s", exc)
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 - CLI reports errors cleanly and exits nonzero.
        logger.error("Indexing failed: %s", exc)
        sys.exit(1)
    finally:
        client.close()

    logger.info(
        "Indexing complete | collection=%s | created=%s | documents=%d | "
        "empty_documents=%d | chunks_acknowledged=%d | failed_batches=%d | elapsed=%.2fs",
        report.collection_name,
        report.collection_created,
        report.documents_processed,
        report.empty_documents,
        report.chunks_acknowledged,
        report.failed_batches,
        report.elapsed_s,
    )


if __name__ == "__main__":
    main()
