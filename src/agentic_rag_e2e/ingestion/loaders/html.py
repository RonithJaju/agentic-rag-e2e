import time

import logfire
from bs4 import BeautifulSoup

from .schemas import (
    ExtractionResult,
    extraction_error,
    extraction_result,
    make_page,
    markdown_table,
    normalize_metadata,
)

_META_FIELDS = {
    "author": "author",
    "description": "subject",
    "keywords": "keywords",
    "generator": "creator",
}


def structured_text(soup: BeautifulSoup) -> str:
    """Keep adjacent tables separate while preserving captions and surrounding text."""
    for table in soup.find_all("table"):
        if table.find("table"):
            continue
        rows = [
            [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
            for row in table.find_all("tr")
        ]
        rendered = markdown_table([row for row in rows if row])
        if rendered:
            if table.caption:
                table.insert_before(table.caption.get_text(" ", strip=True))
            table.clear()
            table.append(rendered)
    return "\n".join(
        f"\n{node}\n"
        if node.parent is not None and node.parent.name == "table"
        else node.strip()
        for node in soup.strings
        if node.strip()
    ).strip()


def extract_html(path: str) -> ExtractionResult:
    start = time.perf_counter()
    try:
        with open(path, encoding="utf-8") as f:
            soup = BeautifulSoup(f.read(), "html.parser")

        title = soup.title
        html_metadata: dict[str, object] = {
            "title": title.get_text(strip=True) if title else None,
        }
        for tag in soup(["script", "style", "meta", "noscript"]):
            if tag.name == "meta":
                name = tag.get("name")
                if isinstance(name, str) and (field := _META_FIELDS.get(name.lower())):
                    html_metadata[field] = tag.get("content")
            tag.extract()

        metadata = normalize_metadata(html_metadata, format="HTML")
        page = make_page(1, structured_text(soup))
        return extraction_result(path, "html", [page], metadata, start)
    except Exception as e:  # noqa: BLE001 - Parser failures use the error-result contract.
        logfire.exception("HTML extraction method failed")

        return extraction_error(path, "HTML extraction method failed.", html=e)
