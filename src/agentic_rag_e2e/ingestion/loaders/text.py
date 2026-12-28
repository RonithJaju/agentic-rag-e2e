import time
from pathlib import Path

import logfire

from .schemas import (
    ExtractionResult,
    extraction_error,
    extraction_result,
    make_page,
    normalize_metadata,
)


def extract_text_from_file(
    path: str, *, preserve_whitespace: bool = False
) -> ExtractionResult:
    start = time.perf_counter()
    try:
        source = Path(path)
        text = source.read_text(encoding="utf-8", errors="ignore")
        if not preserve_whitespace:
            text = text.strip()
        page = make_page(1, text, block_count=len(text.splitlines()))
        metadata = normalize_metadata({"title": source.name}, format="TXT")
        return extraction_result(path, "text", [page], metadata, start)
    except Exception as e:  # noqa: BLE001 - Parser failures use the error-result contract.
        logfire.exception("Text extraction failed")
        return extraction_error(path, "Text extraction method failed.", text=e)
