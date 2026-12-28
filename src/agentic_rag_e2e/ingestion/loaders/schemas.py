import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict


class MetaData(TypedDict):
    format: str | None
    title: str | None
    author: str | None
    subject: str | None
    keywords: str | None
    creator: str | None
    producer: str | None
    creationDate: str | None
    modDate: str | None
    trapped: str | None
    encryption: str | None


def normalize_metadata(
    source: Mapping[str, object] | None = None,
    *,
    format: str | None = None,
) -> MetaData:
    """Normalize native metadata names and fill unavailable fields with None."""
    values = {key.lower(): value for key, value in (source or {}).items()}

    def value(key: str) -> str | None:
        item = values.get(key.lower())
        if item is None or isinstance(item, str):
            return item
        if key == "trapped" and isinstance(item, bool):
            return str(item)
        raise TypeError(f"Metadata field {key!r} must be a string or None")

    return MetaData(
        format=value("format") or format,
        title=value("title"),
        author=value("author"),
        subject=value("subject"),
        keywords=value("keywords"),
        creator=value("creator"),
        producer=value("producer"),
        creationDate=value("creationDate"),
        modDate=value("modDate"),
        trapped=value("trapped"),
        encryption=value("encryption"),
    )


class PageData(TypedDict):
    page_num: int
    text: str
    word_count: int
    block_count: int | None
    image_count: int | None


class ExtractionResult(TypedDict, total=False):
    file: str
    extractor: str
    total_pages: int
    pages: list[PageData]
    metadata: MetaData
    image_count: int | None
    extraction_time_s: float
    error: str
    errors: dict[str, str]


def extraction_error(
    path: str | Path, message: str, **errors: Exception | str
) -> ExtractionResult:
    return ExtractionResult(
        file=str(path),
        error=message,
        errors={name: str(error) for name, error in errors.items()},
    )


def markdown_table(rows: Sequence[Sequence[str | None]]) -> str:
    """Render one physical line per row, using the first row as the header."""
    width = max(map(len, rows), default=0)
    if not width or not any(cell and cell.strip() for row in rows for cell in row):
        return ""

    lines = []
    for row in rows:
        cells = [" ".join((cell or "").split()).replace("|", r"\|") for cell in row]
        cells.extend([""] * (width - len(cells)))
        lines.append("| " + " | ".join(cells) + " |")
    lines.insert(1, "|" + "---|" * width)
    return "\n".join(lines)


def make_page(
    page_num: int,
    text: str,
    *,
    block_count: int | None = None,
    image_count: int | None = None,
) -> PageData:
    return PageData(
        page_num=page_num,
        text=text,
        word_count=len(text.split()),
        block_count=block_count,
        image_count=image_count,
    )


def extraction_result(
    path: str | Path,
    extractor: str,
    pages: list[PageData],
    metadata: MetaData,
    start: float,
    *,
    image_count: int | None = None,
) -> ExtractionResult:
    return ExtractionResult(
        file=str(path),
        extractor=extractor,
        total_pages=len(pages),
        pages=pages,
        metadata=metadata,
        image_count=image_count,
        extraction_time_s=round(time.perf_counter() - start, 4),
    )
