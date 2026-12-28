from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path

import logfire
import pymupdf

from .schemas import (
    ExtractionResult,
    extraction_error,
    extraction_result,
    make_page,
    markdown_table,
    normalize_metadata,
)

type Box = tuple[float, float, float, float]


def _page_with_tables(
    tables: list[tuple[Box, str]],
    words: Iterable[tuple[float, float, float, float, str]],
) -> str:
    """Insert each grid once, excluding only words centered inside its bounds."""
    parts = [(top, left, f"\n{table}\n") for (left, top, _, _), table in tables]
    outside = []
    for x0, y0, x1, y1, word in words:
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        if not any(
            left <= x <= right and top <= y <= bottom
            for (left, top, right, bottom), _ in tables
        ):
            outside.append((y0, x0, word))

    # Keep words on a common baseline together, even beside a narrow table.
    lines: dict[float, list[tuple[float, str]]] = {}
    top = None
    for y, x, word in sorted(outside):
        if top is None or y - top > 3:
            top = y
        lines.setdefault(top, []).append((x, word))
    for y, line in lines.items():
        line.sort()
        parts.append((y, line[0][0], " ".join(w for _, w in line)))
    return "\n".join(text for _, _, text in sorted(parts)).strip()


def extract_with_pymupdf(
    pdf_path: str | Path,
    count_images: bool = False,
) -> ExtractionResult:
    """Extract text and metadata, optionally counting image resources, not instances."""

    path = Path(pdf_path)
    start = time.perf_counter()

    pages = []
    total_images = 0

    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise RuntimeError(f"PDF is password protected: {path}")

        metadata = normalize_metadata(doc.metadata, format="PDF")

        for page_num, page in enumerate(doc, start=1):
            text_page = page.get_textpage(flags=pymupdf.TEXTFLAGS_TEXT)
            tables = [
                (table.bbox, rendered)
                for table in page.find_tables(use_layout=False).tables
                if (rendered := markdown_table(table.extract()))
            ]
            if tables:
                text = _page_with_tables(
                    tables, (w[:5] for w in text_page.extractWORDS())
                )
            else:
                text = page.get_text("text", sort=True, textpage=text_page).strip()
            block_count = len(text_page.extractBLOCKS())
            image_count = None

            if count_images:
                image_count = len(page.get_images())
                total_images += image_count

            pages.append(
                make_page(
                    page_num, text, block_count=block_count, image_count=image_count
                )
            )

    return extraction_result(
        path,
        "pymupdf",
        pages,
        metadata,
        start,
        image_count=total_images if count_images else None,
    )


def extract_with_pdfplumber(
    pdf_path: str | Path,
) -> ExtractionResult:
    """
    Extract text and metadata using pdfplumber.

    Used as a fallback when PyMuPDF extraction fails.

    Note:
        pdfplumber's text line count is not equivalent to PyMuPDF's
        text block count, so block_count is None.
    """

    import pdfplumber

    path = Path(pdf_path)
    start = time.perf_counter()

    with pdfplumber.open(path) as pdf:
        pages = []
        for num, page in enumerate(pdf.pages, start=1):
            tables = [
                (table.bbox, rendered)
                for table in page.find_tables()
                if (rendered := markdown_table(table.extract()))
            ]
            if tables:
                text = _page_with_tables(
                    tables,
                    (
                        (w["x0"], w["top"], w["x1"], w["bottom"], w["text"])
                        for w in page.extract_words()
                    ),
                )
            else:
                text = (page.extract_text() or "").strip()
            pages.append(make_page(num, text))
        metadata = normalize_metadata(pdf.metadata, format="PDF")

    return extraction_result(path, "pdfplumber", pages, metadata, start)


def extract_text_from_pdf(
    pdf_path: str | Path,
    count_images: bool = False,
    use_fallback: bool = True,
) -> ExtractionResult:
    """
    Extract a PDF using PyMuPDF, falling back to pdfplumber
    if the primary extraction fails.

    Returns an error result if both extraction methods fail.
    """
    try:
        return extract_with_pymupdf(pdf_path, count_images=count_images)

    except Exception as primary_error:  # noqa: BLE001 - Parser failures use the error-result contract.
        if not use_fallback:
            logfire.exception("PDF extraction failed; fallback disabled")
            return extraction_error(pdf_path, str(primary_error), pymupdf=primary_error)

        logfire.warning(
            "Primary PDF extractor failed; attempting fallback",
            primary_extractor="pymupdf",
            fallback_extractor="pdfplumber",
            error_type=type(primary_error).__name__,
        )
        try:
            result = extract_with_pdfplumber(pdf_path)
            if count_images:
                logfire.warning(
                    "Image resource counting unavailable in pdfplumber fallback"
                )
            return result

        except Exception as fallback_error:  # noqa: BLE001 - Preserve errors from both parsers.
            logfire.exception("Both PDF extraction methods failed")

            return extraction_error(
                pdf_path,
                "All PDF extraction methods failed.",
                pymupdf=primary_error,
                pdfplumber=fallback_error,
            )
