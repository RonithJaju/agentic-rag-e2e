import time
from pathlib import Path

import logfire

try:
    from unstructured.partition.auto import partition
except ImportError:
    partition = None

from .schemas import ExtractionResult, PageData, normalize_metadata


def extract_text_from_office_file(path: str) -> ExtractionResult:
    start = time.perf_counter()
    if partition is None:
        return {
            "file": str(path),
            "error": "Office extraction requires the 'unstructured' dependency.",
            "errors": {
                "office": "Module 'unstructured' is not installed.",
            },
        }

    try:
        elements = partition(filename=path)

        page_data: list[PageData] = []
        for element in elements:
            page_num = (
                getattr(getattr(element, "metadata", None), "page_number", None) or 1
            )
            raw_text = getattr(element, "text", "") or ""
            text = raw_text.strip()
            page_data.append(
                {
                    "page_num": page_num,
                    "text": text,
                    "word_count": len(text.split()),
                    "block_count": None,
                    "image_count": None,
                }
            )

        return {
            "file": str(path),
            "extractor": "office",
            "total_pages": len(page_data),
            "pages": page_data,
            "metadata": normalize_metadata(
                {"title": Path(path).name},
                format=Path(path).suffix.lstrip(".").upper() or None,
            ),
            "image_count": None,
            "extraction_time_s": round(time.perf_counter() - start, 4),
        }
    except Exception as e:  # noqa: BLE001 - Parser failures use the error-result contract.
        logfire.exception("Office extraction failed")
        return {
            "file": str(path),
            "error": "Office extraction method failed.",
            "errors": {
                "office": str(e),
            },
        }
