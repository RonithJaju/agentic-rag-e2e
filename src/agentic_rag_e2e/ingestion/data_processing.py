"""Batch document extraction, normalization, and chunk processing."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import lru_cache, partial
from pathlib import Path

from agentic_rag_e2e.ingestion.chunking.chonk import (
    DOCUMENT_TYPES,
    Chunk,
    RAGChunkingPipeline,
)
from agentic_rag_e2e.ingestion.loaders.schemas import ExtractionResult
from agentic_rag_e2e.observability import install_auto_tracing

logger = logging.getLogger(__name__)


def _extract_document(file_path: Path, document_type: str) -> ExtractionResult:
    """Import only the parser needed by this worker, after tracing is installed."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        from agentic_rag_e2e.ingestion.loaders.pdf import extract_text_from_pdf

        return extract_text_from_pdf(file_path)
    if document_type == "html":
        from agentic_rag_e2e.ingestion.loaders.html import extract_html

        return extract_html(str(file_path))
    if suffix in {".docx", ".pptx"}:
        from agentic_rag_e2e.ingestion.loaders import office

        return office.extract_text_from_office_file(str(file_path))
    from agentic_rag_e2e.ingestion.loaders.text import extract_text_from_file

    return extract_text_from_file(
        str(file_path), preserve_whitespace=document_type == "code"
    )


@lru_cache(maxsize=4)
def _pipeline(
    document_type: str, chunk_size: int, chunk_overlap: int, min_chunk_size: int
) -> RAGChunkingPipeline:
    """Reuse one pipeline per document type and configuration in each process."""
    return RAGChunkingPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
        document_type=document_type,
    )


def _save_chunks(
    chunks: list[Chunk],
    file_path: Path,
    output_dir: Path,
) -> None:
    """Save generated chunks as JSON."""

    # Include the original extension to avoid filename collisions.
    output_file = output_dir / f"{file_path.name}.chunks.json"

    temp_file = output_file.with_suffix(output_file.suffix + ".tmp")

    try:
        with temp_file.open("w", encoding="utf-8") as f:
            json.dump(
                chunks,
                f,
                indent=2,
                ensure_ascii=False,
                default=lambda obj: (
                    obj.to_dict() if isinstance(obj, Chunk) else str(obj)
                ),
            )

        # Avoid leaving partially written output files.
        temp_file.replace(output_file)

    except Exception:
        temp_file.unlink(missing_ok=True)
        raise


def _batch_process_file(
    file_path: Path,
    *,
    output_dir: Path | None,
    chunk_size: int,
    chunk_overlap: int,
    min_chunk_size: int,
    collect_chunks: bool,
) -> list[Chunk] | int | None:
    """Return chunks or their count. Only None means the file failed."""
    action = "process"
    try:
        document_type = DOCUMENT_TYPES[file_path.suffix.lower()]
        result = _extract_document(file_path, document_type)

        if not result:
            raise RuntimeError("Extractor returned an empty result")

        if "error" in result:
            raise RuntimeError(result["error"])

        pipeline = _pipeline(document_type, chunk_size, chunk_overlap, min_chunk_size)
        if not collect_chunks and output_dir is None:
            count = pipeline.count_extraction_chunks(result)
            outcome: list[Chunk] | int = count
        else:
            chunks = pipeline.chunk_extraction_result(result)
            count = len(chunks)
            outcome = chunks if collect_chunks else count
            if output_dir is not None:
                action = "save chunks for"
                _save_chunks(chunks, file_path, output_dir)
    except Exception:
        logger.exception("Failed to %s %s", action, file_path)
        return None

    logger.info("Processed %s: generated %d chunks", file_path.name, count)
    return outcome


def process_directory(
    dir_path: str | Path,
    output_dir: str | Path | None = None,
    max_workers: int = 4,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    min_chunk_size: int = 100,
    *,
    collect_chunks: bool = True,
) -> list[Chunk]:
    """
    Extract and chunk all supported documents in a directory.

    Args:
        dir_path:
            Directory containing input documents.

        output_dir:
            Optional directory for saving individual chunk JSON files.

        max_workers:
            Number of worker processes. Use 1 for sequential processing.

        chunk_size:
            Target chunk size in characters.

        chunk_overlap:
            Target overlap in characters.

        min_chunk_size:
            Minimum chunk size threshold. Chunks smaller than this are flagged as is_small_chunk.

        collect_chunks:
            Disable to save or validate documents without retaining their chunks.

    Returns:
        Chunks in filename order, or an empty list when collection is disabled.
    """

    directory = Path(dir_path).expanduser()

    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory: {directory}")

    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    RAGChunkingPipeline.validate_sizes(chunk_size, chunk_overlap, min_chunk_size)

    files = sorted(
        (
            path
            for path in directory.iterdir()
            if path.suffix.lower() in DOCUMENT_TYPES and path.is_file()
        ),
        key=lambda path: path.name.lower(),
    )

    if not files:
        logger.info("No supported documents found in %s", directory)
        return []

    output_path = Path(output_dir).expanduser() if output_dir is not None else None

    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)

    worker = partial(
        _batch_process_file,
        output_dir=output_path,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
        collect_chunks=collect_chunks,
    )

    max_workers = min(max_workers, len(files))
    logger.info(
        "Starting document processing: %d files, %d workers",
        len(files),
        max_workers,
    )

    all_chunks: list[Chunk] = []
    chunk_count = 0
    failed_files = 0
    with ExitStack() as stack:
        if max_workers > 1:
            executor = stack.enter_context(
                ProcessPoolExecutor(
                    max_workers=max_workers, initializer=install_auto_tracing
                )
            )
            results = executor.map(worker, files, buffersize=2 * max_workers)
        else:
            results = map(worker, files)

        for chunks in results:
            if chunks is None:
                failed_files += 1
            elif isinstance(chunks, int):
                chunk_count += chunks
            else:
                all_chunks.extend(chunks)

    logger.info(
        "Processing completed: %d/%d successful, %d failed, %d chunks generated",
        len(files) - failed_files,
        len(files),
        failed_files,
        len(all_chunks) if collect_chunks else chunk_count,
    )

    return all_chunks


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Extract and chunk a document directory.",
        argument_default=argparse.SUPPRESS,
    )

    parser.add_argument("dir_path", help="Directory containing input documents.")

    parser.add_argument(
        "--output-dir",
        "--output_dir",
        help="Optional directory for saving chunk JSON files.",
    )

    parser.add_argument(
        "--max-workers",
        "--max_workers",
        type=int,
        help="Maximum number of worker processes.",
    )

    parser.add_argument(
        "--chunk-size",
        "--chunk_size",
        type=int,
        help="Target chunk size in characters.",
    )

    parser.add_argument(
        "--chunk-overlap",
        "--chunk_overlap",
        type=int,
        help="Character overlap between chunks.",
    )

    parser.add_argument(
        "--min-chunk-size",
        "--min_chunk_size",
        type=int,
        help="Minimum chunk size threshold.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    process_directory(**vars(args), collect_chunks=False)


if __name__ == "__main__":
    install_auto_tracing()
    main()
