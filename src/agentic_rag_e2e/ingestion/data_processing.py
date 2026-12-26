"""Batch document extraction, normalization, and chunk processing."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_rag_e2e.ingestion.chunking.chonk import (
    Chunk,
    RAGChunkingPipeline,
    get_document_type,
)
from agentic_rag_e2e.ingestion.loaders.html import extract_html
from agentic_rag_e2e.ingestion.loaders.office import (
    extract_text_from_office_file,
)
from agentic_rag_e2e.ingestion.loaders.pdf import extract_text_from_pdf
from agentic_rag_e2e.ingestion.loaders.text import extract_text_from_file
from agentic_rag_e2e.observability import install_auto_tracing

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

SUPPORTED_PDF_SUFFIXES = {".pdf"}

SUPPORTED_HTML_SUFFIXES = {".html", ".htm"}

SUPPORTED_OFFICE_SUFFIXES = {".docx", ".pptx"}

SUPPORTED_TEXT_SUFFIXES = {
    ".txt",
    ".md",
    ".markdown",
    ".py",
    ".js",
    ".ts",
    ".java",
    ".c",
    ".cpp",
    ".h",
}

SUPPORTED_SUFFIXES = (
    SUPPORTED_PDF_SUFFIXES
    | SUPPORTED_HTML_SUFFIXES
    | SUPPORTED_OFFICE_SUFFIXES
    | SUPPORTED_TEXT_SUFFIXES
)


@dataclass(frozen=True)
class ProcessingTask:
    """Configuration required to process an individual document."""

    file_path: str
    output_dir: str | None
    chunk_size: int
    chunk_overlap: int
    min_chunk_size: int


# ---------------------------------------------------------------------
# Document extraction
# ---------------------------------------------------------------------


def _extract_document(file_path: Path) -> dict[str, Any]:
    """
    Dispatch a document to its corresponding extraction loader.

    All loaders are expected to return a structured extraction result.
    """

    suffix = file_path.suffix.lower()

    if suffix in SUPPORTED_PDF_SUFFIXES:
        return extract_text_from_pdf(file_path)

    if suffix in SUPPORTED_HTML_SUFFIXES:
        return extract_html(str(file_path))

    if suffix in SUPPORTED_OFFICE_SUFFIXES:
        return extract_text_from_office_file(str(file_path))

    if suffix in SUPPORTED_TEXT_SUFFIXES:
        return extract_text_from_file(str(file_path))

    raise ValueError(f"Unsupported file type: {file_path.suffix}")


# ---------------------------------------------------------------------
# Output serialization
# ---------------------------------------------------------------------


def _save_chunks(
    chunks: list[Chunk],
    file_path: Path,
    output_dir: Path,
) -> None:
    """Save generated chunks as JSON."""

    output_dir.mkdir(parents=True, exist_ok=True)

    # Include the original extension to avoid filename collisions.
    output_file = output_dir / f"{file_path.name}.chunks.json"

    temp_file = output_file.with_suffix(output_file.suffix + ".tmp")

    try:
        with temp_file.open("w", encoding="utf-8") as f:
            json.dump(
                [chunk.to_dict() for chunk in chunks],
                f,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

        # Avoid leaving partially written output files.
        temp_file.replace(output_file)

    except Exception:
        temp_file.unlink(missing_ok=True)
        raise

    logger.info(
        "Saved %d chunks to %s",
        len(chunks),
        output_file,
    )


# ---------------------------------------------------------------------
# Individual document processing
# ---------------------------------------------------------------------


def _batch_process_file(
    task: ProcessingTask,
) -> tuple[str, list[Chunk], str | None]:
    """
    Process an individual document.

    Steps:
        1. Extract document content.
        2. Determine document type.
        3. Normalize and chunk extracted content.
        4. Optionally save generated chunks.

    Returns:
        (file_path, chunks, error)
    """

    file_path = Path(task.file_path)

    try:
        logger.info("Processing %s", file_path.name)

        # Step 1: Extract content.
        result = _extract_document(file_path)

        if not result:
            raise RuntimeError("Extractor returned an empty result")

        # Allow partial extraction results if pages were recovered.
        if result.get("error") and not result.get("pages") and not result.get("text"):
            raise RuntimeError(result.get("error", "Document extraction failed"))

        if result.get("error"):
            logger.warning(
                "Partial extraction result for %s: %s",
                file_path.name,
                result["error"],
            )

        # Step 2: Determine document type.
        document_type = get_document_type(file_path)

        # Step 3: Initialize and execute chunking pipeline.
        pipeline = RAGChunkingPipeline(
            chunk_size=task.chunk_size,
            chunk_overlap=task.chunk_overlap,
            min_chunk_size=task.min_chunk_size,
            document_type=document_type,
        )

        chunks = pipeline.chunk_extraction_result(result)

        logger.info(
            "Processed %s: generated %d chunks",
            file_path.name,
            len(chunks),
        )

        # Step 4: Optionally save chunks.
        if task.output_dir is not None:
            try:
                _save_chunks(
                    chunks=chunks,
                    file_path=file_path,
                    output_dir=Path(task.output_dir),
                )
            except Exception as save_exc:
                logger.exception(
                    "Failed to save chunks for %s",
                    file_path.name,
                )
                return str(file_path), [], f"Failed to save chunks: {save_exc}"

        return str(file_path), chunks, None

    except Exception as exc:
        logger.exception(
            "Failed to process %s",
            file_path,
        )

        return str(file_path), [], str(exc)


# ---------------------------------------------------------------------
# Directory processing
# ---------------------------------------------------------------------


def process_directory(
    dir_path: str | Path,
    output_dir: str | Path | None = None,
    max_workers: int = 4,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    min_chunk_size: int = 100,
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
            Target chunk size measured in length_function units (characters by default, or tokens with a tokenizer).

        chunk_overlap:
            Overlap between consecutive chunks measured in length_function units.

        min_chunk_size:
            Minimum chunk size threshold. Chunks smaller than this are flagged as is_small_chunk.

    Returns:
        Flat list of all successfully generated chunks.
    """

    directory = Path(dir_path).expanduser()

    if not directory.exists():
        raise FileNotFoundError(f"Directory does not exist: {directory}")

    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory: {directory}")

    if max_workers < 1:
        raise ValueError("max_workers must be at least 1")

    # Validate chunking configuration before launching workers.
    RAGChunkingPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_size=min_chunk_size,
    )

    # Only process supported files directly inside this directory.
    files = sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ),
        key=lambda path: path.name.lower(),
    )

    if not files:
        logger.info(
            "No supported documents found in %s",
            directory,
        )
        return []

    output_path = Path(output_dir).expanduser() if output_dir is not None else None

    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)

    tasks = [
        ProcessingTask(
            file_path=str(file_path),
            output_dir=(str(output_path) if output_path is not None else None),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_size=min_chunk_size,
        )
        for file_path in files
    ]

    logger.info(
        "Starting document processing: %d files, %d workers",
        len(tasks),
        max_workers,
    )

    # Avoid process creation overhead for a single worker.
    if max_workers == 1:
        results = [_batch_process_file(task) for task in tasks]

    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # executor.map preserves input ordering.
            results = list(
                executor.map(
                    _batch_process_file,
                    tasks,
                )
            )

    # Aggregate results.
    all_chunks: list[Chunk] = []

    successful_files = 0
    failed_files = 0

    for file_path, chunks, error in results:
        if error is not None:
            failed_files += 1
            logger.error(
                "Failed document: %s | %s",
                file_path,
                error,
            )
            continue

        successful_files += 1
        all_chunks.extend(chunks)

    logger.info(
        "Processing completed: %d/%d successful, %d failed, %d chunks generated",
        successful_files,
        len(files),
        failed_files,
        len(all_chunks),
    )

    return all_chunks


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def main() -> None:
    """Command-line entry point."""

    parser = argparse.ArgumentParser(
        description="Extract and chunk a document directory."
    )

    parser.add_argument(
        "dir_path",
        type=str,
        help="Directory containing input documents.",
    )

    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        default=None,
        help="Optional directory for saving chunk JSON files.",
    )

    parser.add_argument(
        "--max-workers",
        "--max_workers",
        dest="max_workers",
        type=int,
        default=4,
        help="Maximum number of worker processes.",
    )

    parser.add_argument(
        "--chunk-size",
        "--chunk_size",
        dest="chunk_size",
        type=int,
        default=1000,
        help="Target chunk size in characters.",
    )

    parser.add_argument(
        "--chunk-overlap",
        "--chunk_overlap",
        dest="chunk_overlap",
        type=int,
        default=200,
        help="Character overlap between chunks.",
    )

    parser.add_argument(
        "--min-chunk-size",
        "--min_chunk_size",
        dest="min_chunk_size",
        type=int,
        default=100,
        help="Minimum chunk size threshold.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    install_auto_tracing()

    process_directory(
        dir_path=args.dir_path,
        output_dir=args.output_dir,
        max_workers=args.max_workers,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        min_chunk_size=args.min_chunk_size,
    )


if __name__ == "__main__":
    main()
