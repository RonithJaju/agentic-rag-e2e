"""Text normalization, logical block parsing, aggregation, and recursive chunking for RAG ingestion."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from langchain_text_splitters import RecursiveCharacterTextSplitter

from agentic_rag_e2e.ingestion.loaders.schemas import ExtractionResult

# ---------------------------------------------------------------------
# Chunk representation
# ---------------------------------------------------------------------


@dataclass
class Chunk:
    """A document chunk with content, provenance, and positional metadata."""

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = ""
    start_index: int = 0
    end_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "content": self.content,
            "metadata": self.metadata,
            "chunk_id": self.chunk_id,
            "start_index": self.start_index,
            "end_index": self.end_index,
        }

    def __len__(self) -> int:
        return len(self.content)

    def __repr__(self) -> str:
        preview = self.content[:40].replace("\n", " ")
        return f"Chunk(id={self.chunk_id!r}, size={len(self)}, preview={preview!r}...)"


# ---------------------------------------------------------------------
# Logical Block representation
# ---------------------------------------------------------------------


@dataclass
class LogicalBlock:
    """
    Represents a coherent structural element before chunking.

    Invariant: For any block parsed from normalized text,
    text[block.start_index:block.end_index] == block.content.
    """

    content: str
    block_type: str  # 'heading', 'paragraph', 'list', 'table', 'code', 'generic'
    start_index: int
    end_index: int
    section_path: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.content)


@dataclass
class BlockGroup:
    """
    A collection of small related blocks grouped before final splitting.

    The group content is a contiguous slice of the normalized source text:
    source_text[start_index:end_index] == content.
    """

    blocks: list[LogicalBlock]
    section_path: list[str]
    start_index: int
    end_index: int
    content: str

    @property
    def block_types(self) -> list[str]:
        return [b.block_type for b in self.blocks]


# ---------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------


class TextNormalizer:
    """
    Normalize extracted text while preserving document structure.

    Code and Markdown receive conservative whitespace treatment
    to avoid damaging indentation and formatting.
    """

    def __init__(
        self,
        normalize_unicode: bool = True,
        clean_control_chars: bool = True,
        dehyphenate: bool = True,
        standardize_bullets: bool = True,
        standardize_quotes: bool = True,
        max_consecutive_newlines: int = 2,
    ) -> None:
        if max_consecutive_newlines < 1:
            raise ValueError("max_consecutive_newlines must be at least 1")

        self.normalize_unicode_enabled = normalize_unicode
        self.clean_control_chars_enabled = clean_control_chars
        self.dehyphenate_enabled = dehyphenate
        self.standardize_bullets_enabled = standardize_bullets
        self.standardize_quotes_enabled = standardize_quotes
        self.max_consecutive_newlines = max_consecutive_newlines

    @staticmethod
    def normalize_unicode(text: str) -> str:
        """Apply Unicode NFKC normalization and remove invisible characters."""
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("\u00a0", " ")
        return re.sub(r"[\u200b\u200c\u200d\u2060\ufeff]", "", text)

    @staticmethod
    def clean_control_characters(text: str) -> str:
        """Remove unwanted control characters while preserving tabs and newlines."""
        text = text.replace("\x0c", "\n\n")
        return re.sub(r"[\x00-\x08\x0b\x0e-\x1f\x7f]", "", text)

    @staticmethod
    def dehyphenate(text: str) -> str:
        """Join words broken across lines by PDF/OCR line wrapping."""
        return re.sub(r"(?<=[A-Za-z])-[ \t]*\n[ \t]*(?=[a-z])", "", text)

    @staticmethod
    def standardize_bullets(text: str) -> str:
        """Normalize common bullet characters to Markdown-style bullets."""
        return re.sub(r"(?m)^[ \t]*[•●○▪▫◦⁃∙*][ \t]+", "- ", text)

    @staticmethod
    def standardize_quotes(text: str) -> str:
        """Normalize smart quotes without modifying dash punctuation."""
        replacements = {
            "“": '"',
            "”": '"',
            "„": '"',
            "‘": "'",
            "’": "'",
            "‚": "'",
        }
        for original, replacement in replacements.items():
            text = text.replace(original, replacement)
        return text

    def standardize_whitespace(
        self,
        text: str,
        preserve_indentation: bool = False,
    ) -> str:
        """Normalize line endings and excessive whitespace."""
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        newline_pattern = r"\n{" + str(self.max_consecutive_newlines + 1) + r",}"
        replacement = "\n" * self.max_consecutive_newlines
        if not preserve_indentation:
            text = re.sub(r"[ \t]+", " ", text)
        trim = str.rstrip if preserve_indentation else str.strip
        text = "\n".join(map(trim, text.split("\n")))
        text = re.sub(newline_pattern, replacement, text)
        return text.strip()

    def normalize(
        self,
        text: str,
        document_type: str = "prose",
    ) -> str:
        """Run the complete normalization pipeline."""
        if not text:
            return ""

        if document_type == "code":
            # Unicode folding and whitespace cleanup can change string literals.
            return text.replace("\r\n", "\n").replace("\r", "\n")

        if self.normalize_unicode_enabled:
            text = self.normalize_unicode(text)

        if self.clean_control_chars_enabled:
            text = self.clean_control_characters(text)

        preserve_indentation = document_type == "markdown"
        if self.dehyphenate_enabled and not preserve_indentation:
            text = self.dehyphenate(text)

        if self.standardize_bullets_enabled:
            text = self.standardize_bullets(text)

        if self.standardize_quotes_enabled and not preserve_indentation:
            text = self.standardize_quotes(text)

        return self.standardize_whitespace(text, preserve_indentation)


# ---------------------------------------------------------------------
# Block Parser
# ---------------------------------------------------------------------


class BlockParser:
    """
    Parses normalized text into LogicalBlock structural units.

    Records exact character offsets in the normalized text such that:
        text[block.start_index:block.end_index] == block.content
    Maintains a hierarchical section_path across sections.
    """

    MARKDOWN_HEADING_REGEX = re.compile(r"^(#{1,6})\s+(.+)$")
    NUMBERED_HEADING_REGEX = re.compile(r"^(?:(?:\d+\.)+\d*|[A-Z]\.)\s+([A-Z].*)$")
    ALL_CAPS_HEADING_REGEX = re.compile(r"^[A-Z0-9\s,:\-]{3,80}$")
    UNDERLINE_REGEX = re.compile(r"^[=\-]{3,}$")
    LIST_ITEM_REGEX = re.compile(r"^(\s*[-*+]|\s*\d+\.|\s*\([a-zA-Z0-9]+\))\s+")

    def __init__(self, document_type: str = "prose") -> None:
        self.document_type = document_type

    def _block_type(self, line: str, next_line: str) -> str:
        if line.startswith(("```", "~~~")):
            return "code"
        if self.UNDERLINE_REGEX.match(next_line):
            return "underlined"
        if (
            self.MARKDOWN_HEADING_REGEX.match(line)
            or self.NUMBERED_HEADING_REGEX.match(line)
            or (
                self.ALL_CAPS_HEADING_REGEX.match(line)
                and any(c.isalpha() for c in line)
            )
        ):
            return "heading"
        if line.startswith("|") or line.endswith("|") or " | " in line:
            return "table"
        if self.LIST_ITEM_REGEX.match(line):
            return "list"
        return "paragraph"

    def parse(self, text: str) -> list[LogicalBlock]:
        """Parse normalized text, preserving source offsets and section paths."""
        if self.document_type == "code":
            return [LogicalBlock(text, "code", 0, len(text))] if text.strip() else []

        blocks: list[LogicalBlock] = []
        section_path: list[str] = []
        lines = text.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))

        def kind_at(index: int) -> str:
            following = lines[index + 1].strip() if index + 1 < len(lines) else ""
            return self._block_type(lines[index].strip(), following)

        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue
            start = offsets[i] + len(line) - len(line.lstrip())
            kind = kind_at(i)
            metadata: dict[str, Any] = {}
            i += 1
            if kind == "code":
                fence = stripped[:3]
                while i < len(lines):
                    i += 1
                    if lines[i - 1].strip().startswith(fence):
                        break
            elif kind == "underlined":
                i += 1
                section_path = [stripped]
                metadata = {"heading_title": stripped}
            elif kind == "heading":
                if match := self.MARKDOWN_HEADING_REGEX.match(stripped):
                    level = len(match[1])
                    title = match[2].strip()
                    section_path = section_path[: level - 1] + [title]
                    metadata = {"level": level, "heading_title": title}
                else:
                    section_path = [stripped]
                    metadata = {"heading_title": stripped}
            elif kind == "table":
                while i < len(lines) and "|" in lines[i]:
                    i += 1
            elif kind == "list":
                while i < len(lines) and lines[i].strip():
                    if not (
                        lines[i].startswith(("  ", "\t"))
                        or self.LIST_ITEM_REGEX.match(lines[i].strip())
                    ):
                        break
                    i += 1
            else:
                while i < len(lines) and lines[i].strip() and kind_at(i) == "paragraph":
                    i += 1

            content = (
                stripped
                if kind == "heading"
                else text[start : offsets[i]].rstrip("\r\n")
            )
            blocks.append(
                LogicalBlock(
                    content=content,
                    block_type="heading" if kind == "underlined" else kind,
                    start_index=start,
                    end_index=start + len(content),
                    section_path=section_path.copy(),
                    metadata=metadata,
                )
            )

        return blocks


# ---------------------------------------------------------------------
# Block Aggregator
# ---------------------------------------------------------------------


class BlockAggregator:
    """
    Groups related small blocks using explicit structural relationship rules:
        - Heading + Paragraph / List / Table / Code: Combine
        - Heading + Heading: Do NOT combine (new sub-section)
        - Paragraph + Paragraph: Combine if same section and size permits
        - List + List: Combine if same section and size permits
        - Table / Code + Paragraph: Kept separate
        - Paragraph + Table / Code: Kept separate
        - A heading stays separate when the following block would exceed max_size.

    Invariant: BlockGroup.content is an exact contiguous slice of source_text:
    source_text[group.start_index:group.end_index] == group.content.
    """

    def __init__(
        self,
        max_size: int = 1000,
        min_chunk_size: int = 100,
        length_function: Callable[[str], int] = len,
    ) -> None:
        self.max_size = max_size
        self.min_chunk_size = min_chunk_size
        self.length_function = length_function

    @staticmethod
    def _can_combine(
        current_block: LogicalBlock,
        next_block: LogicalBlock,
    ) -> bool:
        c_type = current_block.block_type
        n_type = next_block.block_type
        if c_type == "heading":
            return n_type in ("paragraph", "list", "table", "code")
        return (
            c_type == n_type
            and c_type in ("paragraph", "list")
            and current_block.section_path == next_block.section_path
        )

    def aggregate(
        self, blocks: list[LogicalBlock], source_text: str
    ) -> list[BlockGroup]:
        """
        Aggregate blocks into coherent contiguous groups.

        Group content is sliced directly from source_text[start:end] ensuring
        exact character offset alignment without synthetic joins.
        """
        groups: list[BlockGroup] = []
        i = 0
        while i < len(blocks):
            first = i
            start = blocks[first].start_index
            i += 1
            while i < len(blocks) and self._can_combine(blocks[i - 1], blocks[i]):
                end = blocks[i].end_index
                size = (
                    end - start
                    if self.length_function is len
                    else self.length_function(source_text[start:end])
                )
                if size > self.max_size:
                    break
                i += 1

            end = blocks[i - 1].end_index
            groups.append(
                BlockGroup(
                    blocks=blocks[first:i],
                    section_path=blocks[first].section_path,
                    start_index=start,
                    end_index=end,
                    content=source_text[start:end],
                )
            )

        return groups


type Split = tuple[str, int, int, int, list[dict[str, int]] | None]


class BlockSplitter:
    """
    Splits oversized blocks and block groups using structure-aware splitting:
        - Tables: row-level splitting preserving column headers and emitting exact source_spans
        - Code: logical line and boundary-aware splitting
        - Prose/Generic: recursive character/sentence splitting with overlap.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        length_function: Callable[[str], int] = len,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.length_function = length_function
        self.separators = separators or [
            "\n\n",
            "\n",
            ". ",
            "? ",
            "! ",
            "; ",
            ", ",
            " ",
            "",
        ]

    def _splitter(self, separators: list[str]) -> RecursiveCharacterTextSplitter:
        return RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=separators,
            length_function=self.length_function,
            keep_separator=True,
            strip_whitespace=False,
        )

    @cached_property
    def text_splitter(self) -> RecursiveCharacterTextSplitter:
        return self._splitter(self.separators)

    @cached_property
    def code_splitter(self) -> RecursiveCharacterTextSplitter:
        return self._splitter(
            [
                "\nclass ",
                "\ndef ",
                "\n    def ",
                "\n\tdef ",
                "\n\n",
                "\n",
                ";",
                " ",
                "",
            ],
        )

    def split_table(
        self,
        block: LogicalBlock,
        source_text: str,
    ) -> list[Split]:
        """
        Split an oversized Markdown table at row boundaries, repeating the column header in every chunk.

        Returns list of (content, start_index, end_index, overlap_units, source_spans).
        """
        lines = block.content.splitlines(keepends=True)
        if len(lines) <= 2:
            return [
                (
                    block.content,
                    block.start_index,
                    block.end_index,
                    0,
                    [{"start": block.start_index, "end": block.end_index}],
                )
            ]

        header_start = block.start_index
        offset = header_start + len(lines[0]) + len(lines[1])
        header_text = source_text[header_start:offset].rstrip("\r\n")
        header_end = header_start + len(header_text)
        header_size = self.length_function(header_text)
        chunks: list[Split] = []

        def emit(start: int, end: int) -> None:
            content = source_text[start:end]
            spans = [{"start": start, "end": end}]
            if start != header_start:
                content = header_text + "\n" + content
                spans.insert(0, {"start": header_start, "end": header_end})
            chunks.append((content, start, end, 0, spans))

        start, end, size = header_start, header_end, header_size
        for i in range(2, len(lines)):
            row = lines[i].rstrip("\r\n")
            row_size = self.length_function("\n" + row)
            # Keep the first row with the header even if it exceeds the budget.
            if i > 2 and size + row_size > self.chunk_size:
                emit(start, end)
                start, size = offset, header_size
            size += row_size
            end = offset + len(row)
            offset += len(lines[i])
        emit(start, end)
        return chunks

    def split_group(
        self,
        group: BlockGroup,
        source_text: str,
    ) -> list[Split]:
        """
        Split a BlockGroup into overlapping chunks if it exceeds chunk_size.

        Returns list of (content, start_index, end_index, overlap_units, source_spans).
        """
        content = group.content
        group_size = self.length_function(content)

        whole: Split = (content, group.start_index, group.end_index, 0, None)
        if group_size <= self.chunk_size:
            return [whole]

        block_type = group.blocks[0].block_type if len(group.blocks) == 1 else None
        if block_type == "table":
            return self.split_table(group.blocks[0], source_text)
        splitter = self.code_splitter if block_type == "code" else self.text_splitter

        splits: list[Split] = []
        previous_end = 0
        for piece in splitter.split_text(content):
            # Locate before trimming: adjacent windows can share a visible prefix.
            search_from = max(0, previous_end - len(piece) + 1)
            if self.length_function is len:
                search_from = max(search_from, previous_end - self.chunk_overlap)
            start = content.find(piece, search_from)
            while (
                0 <= start < previous_end
                and self.length_function(content[start:previous_end])
                > self.chunk_overlap
            ):
                start = content.find(piece, start + 1)
            if start < 0:
                raise ValueError("Splitter returned a chunk without a source offset")
            previous_end = start + len(piece)
            if not piece.strip():
                continue
            if block_type != "code":
                start += len(piece) - len(piece.lstrip())
                piece = piece.strip()
            chunk_start = group.start_index + start
            chunk_end = chunk_start + len(piece)
            overlap = max(0, splits[-1][2] - chunk_start) if splits else 0
            overlap_units = self.length_function(piece[:overlap]) if overlap else 0
            splits.append((piece, chunk_start, chunk_end, overlap_units, None))

        return splits or [whole]


# ---------------------------------------------------------------------
# Chunk Finalizer
# ---------------------------------------------------------------------


class ChunkFinalizer:
    """Assigns deterministic IDs, accurate offsets, structural metadata, and provenance."""

    @staticmethod
    def generate_chunk_id(
        content: str,
        source: str,
        start_index: int,
        end_index: int,
        page_num: int | None = None,
    ) -> str:
        """Generate a deterministic UUID suitable for a Qdrant point ID."""
        name = f"{source}|{page_num}|{start_index}|{end_index}|{content}"
        return str(uuid5(NAMESPACE_URL, name))

    @staticmethod
    def finalize(
        raw_chunks: Iterable[dict[str, Any]],
        source: str,
        base_metadata: dict[str, Any],
        min_chunk_size: int = 100,
        length_function: Callable[[str], int] = len,
    ) -> list[Chunk]:
        """Convert intermediate chunk specifications into finalized Chunk objects."""
        finalized: list[Chunk] = []

        for index, item in enumerate(raw_chunks):
            content = item["content"]
            page_num = item.get("page_num", base_metadata.get("page_num", 1))
            start_index = item["start_index"]
            end_index = item["end_index"]

            chunk_id = ChunkFinalizer.generate_chunk_id(
                content=content,
                source=source,
                start_index=start_index,
                end_index=end_index,
                page_num=page_num,
            )

            chunk_len = length_function(content)
            block_types = item.get("block_types", [])

            metadata: dict[str, Any] = {
                **base_metadata,
                **item.get("metadata", {}),
                "page_num": page_num,
                "section_path": item.get("section_path", []),
                "block_types": block_types,
                "primary_block_type": item.get("primary_block_type", "generic"),
                "has_heading": "heading" in block_types,
                "has_table": "table" in block_types,
                "has_code": "code" in block_types,
                "chunk_index": index,
                "chunk_size": chunk_len,
                "word_count": len(content.split()),
                "overlap_units": item.get("overlap_units", 0),
                "is_small_chunk": chunk_len < min_chunk_size,
                "preview": (content[:100] + "..." if len(content) > 100 else content),
            }

            if item.get("source_spans"):
                metadata["source_spans"] = item["source_spans"]

            finalized.append(
                Chunk(
                    content=content,
                    metadata=metadata,
                    chunk_id=chunk_id,
                    start_index=start_index,
                    end_index=end_index,
                )
            )

        for chunk in finalized:
            chunk.metadata["total_chunks"] = len(finalized)
        return finalized


# ---------------------------------------------------------------------
# RAG Chunking Pipeline (Public Interface)
# ---------------------------------------------------------------------


class RAGChunkingPipeline:
    """
    Production-ready structure-aware chunking pipeline for RAG systems.

    Coordinates:
        1. TextNormalizer: Text normalization and artifact cleanup
        2. BlockParser: Identification of headings, paragraphs, lists, tables, code
        3. BlockAggregator: Structure-aware aggregation with explicit relationship rules
        4. BlockSplitter: Oversized block splitting with token/character overlap
        5. ChunkFinalizer: Deterministic IDs, provenance, and rich contextual metadata.
    """

    @staticmethod
    def validate_sizes(
        chunk_size: int, chunk_overlap: int, min_chunk_size: int
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if min_chunk_size < 0:
            raise ValueError("min_chunk_size cannot be negative")

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        min_chunk_size: int = 100,
        document_type: str = "prose",
        separators: list[str] | None = None,
        normalizer: TextNormalizer | None = None,
        length_function: Callable[[str], int] = len,
    ) -> None:
        self.validate_sizes(chunk_size, chunk_overlap, min_chunk_size)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
        self.document_type = document_type
        self.length_function = length_function

        self.normalizer = normalizer or TextNormalizer()
        self.parser = BlockParser(document_type=document_type)
        self.aggregator = BlockAggregator(
            max_size=chunk_size,
            min_chunk_size=min_chunk_size,
            length_function=length_function,
        )
        self.splitter = BlockSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=length_function,
            separators=separators,
        )

    def _split_page(self, text: str) -> Iterator[tuple[BlockGroup, list[Split]]]:
        if not text or text.isspace():
            return
        normalized_text = self.normalizer.normalize(text, self.document_type)
        blocks = self.parser.parse(normalized_text)
        for group in self.aggregator.aggregate(blocks, normalized_text):
            yield group, self.splitter.split_group(group, normalized_text)

    def count_extraction_chunks(self, result: ExtractionResult) -> int:
        """Count splits without constructing IDs, metadata or Chunk objects."""
        return sum(
            len(splits)
            for page in result.get("pages", [])
            for _, splits in self._split_page(page["text"])
        )

    def _chunk_page_text(
        self, text: str, page_metadata: dict[str, Any], source: str
    ) -> Iterator[dict[str, Any]]:
        page_num = page_metadata.get("page_num", 1)
        for group, splits in self._split_page(text):
            b_types = group.block_types
            primary_type = max(dict.fromkeys(b_types), key=b_types.count)
            table_id = None
            if b_types == ["table"] and len(splits) > 1:
                key = f"{source}|{page_num}|{group.start_index}"
                table_id = hashlib.sha256(key.encode()).hexdigest()[:24]

            for part, (content, start_idx, end_idx, overlap_units, spans) in enumerate(
                splits, 1
            ):
                metadata = page_metadata
                if table_id:
                    metadata = {
                        **page_metadata,
                        "table_id": table_id,
                        "table_part": part,
                        "table_total_parts": len(splits),
                    }
                yield {
                    "content": content,
                    "start_index": start_idx,
                    "end_index": end_idx,
                    "overlap_units": overlap_units,
                    "source_spans": spans,
                    "section_path": list(group.section_path),
                    "block_types": b_types,
                    "primary_block_type": primary_type,
                    "page_num": page_num,
                    "metadata": metadata,
                }

    def chunk(
        self,
        text: str,
        source_metadata: dict[str, Any] | None = None,
    ) -> list[Chunk]:
        """Normalize and chunk raw text using structure-aware block processing."""
        metadata = dict(source_metadata or {})
        source = str(
            metadata.get("source")
            or metadata.get("file")
            or metadata.get("filename")
            or ""
        )

        return ChunkFinalizer.finalize(
            raw_chunks=self._chunk_page_text(text, metadata, source),
            source=source,
            base_metadata={},
            min_chunk_size=self.min_chunk_size,
            length_function=self.length_function,
        )

    def chunk_extraction_result(
        self,
        result: ExtractionResult | Mapping[str, Any],
    ) -> list[Chunk]:
        """
        Chunk the structured output of a document loader page-by-page.

        Each page is processed independently to maintain strict provenance
        and citation integrity.
        """
        pages = result.get("pages")
        if not pages:
            return []

        file_path = str(result.get("file", ""))
        filename = Path(file_path).name if file_path else "unknown"
        doc_metadata = result.get("metadata") or {}

        base_metadata: dict[str, Any] = {
            "source": file_path,
            "filename": filename,
            "extractor": result.get("extractor"),
            "total_pages": result.get("total_pages", len(pages)),
            "document_type": self.document_type,
        }
        for k, v in doc_metadata.items():
            if v is not None and k not in base_metadata:
                base_metadata[k] = v

        def page_chunks() -> Iterator[dict[str, Any]]:
            for page in pages:
                page_meta = {"page_num": page.get("page_num", 1)}
                for name in ("word_count", "block_count", "image_count"):
                    if (value := page.get(name)) is not None:
                        page_meta[f"page_{name}"] = value
                yield from self._chunk_page_text(
                    page.get("text") or "", page_meta, file_path
                )

        return ChunkFinalizer.finalize(
            raw_chunks=page_chunks(),
            source=file_path,
            base_metadata=base_metadata,
            min_chunk_size=self.min_chunk_size,
            length_function=self.length_function,
        )


DOCUMENT_TYPES = {
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".markdown": "markdown",
    ".py": "code",
    ".js": "code",
    ".ts": "code",
    ".java": "code",
    ".c": "code",
    ".cpp": "code",
    ".h": "code",
    ".pdf": "prose",
    ".docx": "prose",
    ".pptx": "prose",
    ".txt": "prose",
}


def get_document_type(file_path: str | Path) -> str:
    """Infer the document type used for normalization and chunking."""
    return DOCUMENT_TYPES.get(Path(file_path).suffix.lower(), "prose")
