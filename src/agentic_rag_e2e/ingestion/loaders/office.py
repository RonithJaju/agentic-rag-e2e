import time
from pathlib import Path

import logfire
from bs4 import BeautifulSoup

try:
    from unstructured.partition.auto import partition
except ImportError:
    partition = None

from .html import structured_text
from .schemas import (
    ExtractionResult,
    extraction_error,
    extraction_result,
    make_page,
    normalize_metadata,
)


def extract_text_from_office_file(path: str) -> ExtractionResult:
    start = time.perf_counter()
    if partition is None:
        return extraction_error(
            path,
            "Office extraction requires the 'unstructured' dependency.",
            office="Module 'unstructured' is not installed.",
        )

    try:
        by_page: dict[int, list[str]] = {}
        for element in partition(filename=path):
            info = getattr(element, "metadata", None)
            page_num = getattr(info, "page_number", None) or 1
            text = (getattr(element, "text", "") or "").strip()
            if markup := getattr(info, "text_as_html", None):
                soup = BeautifulSoup(markup, "html.parser")
                if soup.table:
                    text = structured_text(soup) or text
            by_page.setdefault(page_num, []).append(text)

        pages = [make_page(num, "\n\n".join(parts)) for num, parts in by_page.items()]

        source = Path(path)
        metadata = normalize_metadata(
            {"title": source.name}, format=source.suffix.lstrip(".").upper() or None
        )
        return extraction_result(path, "office", pages, metadata, start)
    except Exception as e:  # noqa: BLE001 - Parser failures use the error-result contract.
        logfire.exception("Office extraction failed")
        return extraction_error(path, "Office extraction method failed.", office=e)
