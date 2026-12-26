"""Text normalization, logical block parsing, aggregation, and recursive chunking for RAG ingestion."""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
        unescape_html: bool = True,
        clean_control_chars: bool = True,
        dehyphenate: bool = True,
        standardize_bullets: bool = True,
        standardize_quotes: bool = True,
        max_consecutive_newlines: int = 2,
    ) -> None:
        if max_consecutive_newlines < 1:
            raise ValueError("max_consecutive_newlines must be at least 1")

        self.normalize_unicode_enabled = normalize_unicode
        self.unescape_html_enabled = unescape_html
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
    def unescape_html_entities(text: str) -> str:
        """Decode HTML entities."""
        return html.unescape(text)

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
        text = re.sub(newline_pattern, replacement, text)

        lines: list[str] = []
        for line in text.split("\n"):
            if preserve_indentation:
                lines.append(line.rstrip())
            else:
                line = re.sub(r"[ \t]+", " ", line).strip()
                lines.append(line)

        text = "\n".join(lines)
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

        if self.normalize_unicode_enabled:
            text = self.normalize_unicode(text)

        if self.unescape_html_enabled and document_type == "html":
            text = self.unescape_html_entities(text)

        if self.clean_control_chars_enabled:
            text = self.clean_control_characters(text)

        if self.dehyphenate_enabled and document_type not in ("code", "markdown"):
            text = self.dehyphenate(text)

        if self.standardize_bullets_enabled and document_type != "code":
            text = self.standardize_bullets(text)

        if self.standardize_quotes_enabled and document_type not in (
            "code",
            "markdown",
        ):
            text = self.standardize_quotes(text)

        preserve_indentation = document_type in ("code", "markdown")
        return self.standardize_whitespace(
            text,
            preserve_indentation=preserve_indentation,
        )


def normalize_text(text: str, document_type: str = "prose") -> str:
    """Convenience function for normalizing text."""
    return TextNormalizer().normalize(text, document_type)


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

    def parse(self, text: str) -> list[LogicalBlock]:
        """
        Parse normalized text into LogicalBlocks with exact source offsets.

        Guarantee: For every block, text[block.start_index:block.end_index] == block.content.
        """
        if not text or not text.strip():
            return []

        blocks: list[LogicalBlock] = []
        section_path: list[str] = []

        # Split text into lines preserving line boundary character offsets
        lines_with_offsets: list[tuple[str, int, int]] = []
        curr = 0
        for line in text.splitlines(keepends=True):
            lines_with_offsets.append((line, curr, curr + len(line)))
            curr += len(line)

        num_lines = len(lines_with_offsets)
        i = 0

        while i < num_lines:
            line, line_start, line_end = lines_with_offsets[i]
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            next_line = (
                lines_with_offsets[i + 1][0] if i + 1 < num_lines else None
            )

            # 1. Fenced Code Block (``` or ~~~)
            if stripped.startswith(("```", "~~~")):
                fence = stripped[:3]
                start_idx = line_start + (len(line) - len(line.lstrip()))
                i += 1
                end_idx = line_end
                while i < num_lines:
                    c_line, _, c_end = lines_with_offsets[i]
                    i += 1
                    end_idx = c_end
                    if c_line.strip().startswith(fence):
                        break
                content = text[start_idx:end_idx].rstrip("\r\n")
                end_idx = start_idx + len(content)
                blocks.append(
                    LogicalBlock(
                        content=content,
                        block_type="code",
                        start_index=start_idx,
                        end_index=end_idx,
                        section_path=list(section_path),
                    )
                )
                continue

            # 2. Underlined Heading (e.g. Title\n---)
            if next_line and self.UNDERLINE_REGEX.match(next_line.strip()):
                start_idx = line_start + (len(line) - len(line.lstrip()))
                _, _, next_end = lines_with_offsets[i + 1]
                i += 2
                content = text[start_idx:next_end].rstrip("\r\n")
                end_idx = start_idx + len(content)
                section_path = [stripped]
                blocks.append(
                    LogicalBlock(
                        content=content,
                        block_type="heading",
                        start_index=start_idx,
                        end_index=end_idx,
                        section_path=list(section_path),
                        metadata={"heading_title": stripped},
                    )
                )
                continue

            # 3. Markdown / Numbered / All-Caps Heading
            m_head = self.MARKDOWN_HEADING_REGEX.match(stripped)
            m_num = self.NUMBERED_HEADING_REGEX.match(stripped)
            m_caps = (
                self.ALL_CAPS_HEADING_REGEX.match(stripped)
                and any(c.isalpha() for c in stripped)
                and not stripped.endswith(".")
            )

            if m_head or m_num or m_caps:
                start_idx = line_start + (len(line) - len(line.lstrip()))
                content = stripped
                end_idx = start_idx + len(content)

                if m_head:
                    lvl = len(m_head.group(1))
                    h_title = m_head.group(2).strip()
                    if lvl == 1:
                        section_path = [h_title]
                    elif lvl <= len(section_path) + 1:
                        section_path = section_path[: lvl - 1] + [h_title]
                    else:
                        section_path.append(h_title)
                    meta = {"level": lvl, "heading_title": h_title}
                else:
                    section_path = [stripped]
                    meta = {"heading_title": stripped}

                blocks.append(
                    LogicalBlock(
                        content=content,
                        block_type="heading",
                        start_index=start_idx,
                        end_index=end_idx,
                        section_path=list(section_path),
                        metadata=meta,
                    )
                )
                i += 1
                continue

            # 4. Table (lines containing '|' with table formatting)
            if "|" in stripped and (
                stripped.startswith("|")
                or stripped.endswith("|")
                or " | " in stripped
            ):
                start_idx = line_start + (len(line) - len(line.lstrip()))
                end_idx = line_end
                i += 1
                while i < num_lines:
                    t_line, _, t_end = lines_with_offsets[i]
                    if "|" not in t_line:
                        break
                    i += 1
                    end_idx = t_end
                content = text[start_idx:end_idx].rstrip("\r\n")
                end_idx = start_idx + len(content)
                blocks.append(
                    LogicalBlock(
                        content=content,
                        block_type="table",
                        start_index=start_idx,
                        end_index=end_idx,
                        section_path=list(section_path),
                    )
                )
                continue

            # 5. List block (including indented continuation lines)
            if self.LIST_ITEM_REGEX.match(stripped):
                start_idx = line_start + (len(line) - len(line.lstrip()))
                end_idx = line_end
                i += 1
                while i < num_lines:
                    l_line, _, l_end = lines_with_offsets[i]
                    l_strip = l_line.strip()
                    if not l_strip:
                        break
                    is_item = self.LIST_ITEM_REGEX.match(l_strip)
                    is_indent = (
                        l_line.startswith(("    ", "\t", "  "))
                    )
                    if not (is_item or is_indent):
                        break
                    i += 1
                    end_idx = l_end
                content = text[start_idx:end_idx].rstrip("\r\n")
                end_idx = start_idx + len(content)
                blocks.append(
                    LogicalBlock(
                        content=content,
                        block_type="list",
                        start_index=start_idx,
                        end_index=end_idx,
                        section_path=list(section_path),
                    )
                )
                continue

            # 6. Paragraph
            start_idx = line_start + (len(line) - len(line.lstrip()))
            end_idx = line_end
            i += 1
            while i < num_lines:
                p_line, _, p_end = lines_with_offsets[i]
                p_strip = p_line.strip()
                if not p_strip:
                    break
                if (
                    self.MARKDOWN_HEADING_REGEX.match(p_strip) or self.NUMBERED_HEADING_REGEX.match(p_strip) or self.ALL_CAPS_HEADING_REGEX.match(p_strip) and any(c.isalpha() for c in p_strip) and not p_strip.endswith(".") or "|" in p_strip and (p_strip.startswith("|") or p_strip.endswith("|") or " | " in p_strip) or self.LIST_ITEM_REGEX.match(p_strip) or p_strip.startswith(("```", "~~~")) or i + 1 < num_lines and self.UNDERLINE_REGEX.match(lines_with_offsets[i + 1][0].strip())
                ):
                    break
                i += 1
                end_idx = p_end
            content = text[start_idx:end_idx].rstrip("\r\n")
            end_idx = start_idx + len(content)
            blocks.append(
                LogicalBlock(
                    content=content,
                    block_type="paragraph",
                    start_index=start_idx,
                    end_index=end_idx,
                    section_path=list(section_path),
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
        - Heading orphan prevention: never leave a heading alone at chunk end.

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

    def _can_combine(
        self,
        current_block: LogicalBlock,
        next_block: LogicalBlock,
        tentative_span_content: str,
    ) -> bool:
        """Check if current block and next block may be aggregated according to relationship rules."""
        tentative_size = self.length_function(tentative_span_content)
        if tentative_size > self.max_size:
            return False

        c_type = current_block.block_type
        n_type = next_block.block_type

        # Headings combine with following content (paragraphs, lists, tables, code)
        if c_type == "heading" and n_type in (
            "paragraph",
            "list",
            "table",
            "code",
        ):
            return True

        # Heading + Heading should NOT combine
        if c_type == "heading" and n_type == "heading":
            return False

        # Paragraphs in the same section may combine
        if c_type == "paragraph" and n_type == "paragraph":
            return current_block.section_path == next_block.section_path

        # Lists in the same section may combine
        if c_type == "list" and n_type == "list":
            return current_block.section_path == next_block.section_path

        # Tables and Code are atomic structural units; keep separate from paragraphs
        if "table" in (c_type, n_type) or "code" in (c_type, n_type):
            return False

        return False

    def aggregate(
        self, blocks: list[LogicalBlock], source_text: str
    ) -> list[BlockGroup]:
        """
        Aggregate blocks into coherent contiguous groups.

        Group content is sliced directly from source_text[start:end] ensuring
        exact character offset alignment without synthetic joins.
        """
        if not blocks:
            return []

        groups: list[BlockGroup] = []
        current_blocks: list[LogicalBlock] = []

        i = 0
        while i < len(blocks):
            block = blocks[i]

            if not current_blocks:
                current_blocks.append(block)
                i += 1
                continue

            last_block = current_blocks[-1]
            tentative_start = current_blocks[0].start_index
            tentative_end = block.end_index
            tentative_content = source_text[tentative_start:tentative_end]

            if self._can_combine(last_block, block, tentative_content):
                current_blocks.append(block)
                i += 1
            else:
                # Rule: Avoid orphaned heading at the very end of current_blocks
                if (
                    len(current_blocks) > 1
                    and current_blocks[-1].block_type == "heading"
                ):
                    orphan_heading = current_blocks.pop()
                    g_start = current_blocks[0].start_index
                    g_end = current_blocks[-1].end_index
                    groups.append(
                        BlockGroup(
                            blocks=list(current_blocks),
                            section_path=current_blocks[0].section_path,
                            start_index=g_start,
                            end_index=g_end,
                            content=source_text[g_start:g_end],
                        )
                    )
                    current_blocks = [orphan_heading]
                    continue

                g_start = current_blocks[0].start_index
                g_end = current_blocks[-1].end_index
                groups.append(
                    BlockGroup(
                        blocks=list(current_blocks),
                        section_path=current_blocks[0].section_path,
                        start_index=g_start,
                        end_index=g_end,
                        content=source_text[g_start:g_end],
                    )
                )
                current_blocks = [block]
                i += 1

        if current_blocks:
            g_start = current_blocks[0].start_index
            g_end = current_blocks[-1].end_index
            groups.append(
                BlockGroup(
                    blocks=list(current_blocks),
                    section_path=current_blocks[0].section_path,
                    start_index=g_start,
                    end_index=g_end,
                    content=source_text[g_start:g_end],
                )
            )

        return groups


# ---------------------------------------------------------------------
# Block Splitter
# ---------------------------------------------------------------------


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

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=self.separators,
            length_function=length_function,
            add_start_index=True,
            keep_separator=True,
        )

        self.code_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=[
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
            length_function=length_function,
            add_start_index=True,
            keep_separator=True,
        )

    def split_table(
        self,
        block: LogicalBlock,
        source_text: str,
    ) -> list[tuple[str, int, int, int, list[dict[str, int]]]]:
        """
        Split an oversized Markdown table at row boundaries, repeating the column header in every chunk.

        Returns list of (content, start_index, end_index, overlap_units, source_spans).
        """
        table_content = block.content
        lines_info: list[tuple[str, int, int]] = []
        curr = block.start_index
        for line in table_content.splitlines(keepends=True):
            line_str = line.rstrip("\r\n")
            lines_info.append((line_str, curr, curr + len(line_str)))
            curr += len(line)

        if len(lines_info) <= 2:
            return [
                (
                    block.content,
                    block.start_index,
                    block.end_index,
                    0,
                    [{"start": block.start_index, "end": block.end_index}],
                )
            ]

        header_start = lines_info[0][1]
        header_end = lines_info[1][2]
        header_text = source_text[header_start:header_end]
        header_size = self.length_function(header_text)
        data_rows_info = lines_info[2:]

        chunks: list[tuple[str, int, int, int, list[dict[str, int]]]] = []
        current_rows: list[tuple[str, int, int]] = []
        current_size = header_size
        chunk_idx = 0

        for row_info in data_rows_info:
            row_text = row_info[0]
            row_size = self.length_function("\n" + row_text)

            if current_size + row_size <= self.chunk_size or not current_rows:
                current_rows.append(row_info)
                current_size += row_size
            else:
                row_batch_start = current_rows[0][1]
                row_batch_end = current_rows[-1][2]

                if chunk_idx == 0:
                    # First chunk is contiguous from header_start to row_batch_end
                    c_content = source_text[header_start:row_batch_end]
                    c_spans = [{"start": header_start, "end": row_batch_end}]
                    chunks.append(
                        (
                            c_content,
                            header_start,
                            row_batch_end,
                            0,
                            c_spans,
                        )
                    )
                else:
                    # Subsequent chunks repeat header non-contiguously
                    batch_text = source_text[row_batch_start:row_batch_end]
                    c_content = header_text + "\n" + batch_text
                    c_spans = [
                        {"start": header_start, "end": header_end},
                        {"start": row_batch_start, "end": row_batch_end},
                    ]
                    chunks.append(
                        (
                            c_content,
                            row_batch_start,
                            row_batch_end,
                            0,
                            c_spans,
                        )
                    )

                chunk_idx += 1
                current_rows = [row_info]
                current_size = header_size + row_size

        if current_rows:
            row_batch_start = current_rows[0][1]
            row_batch_end = current_rows[-1][2]
            if chunk_idx == 0:
                c_content = source_text[header_start:row_batch_end]
                c_spans = [{"start": header_start, "end": row_batch_end}]
                chunks.append(
                    (
                        c_content,
                        header_start,
                        row_batch_end,
                        0,
                        c_spans,
                    )
                )
            else:
                batch_text = source_text[row_batch_start:row_batch_end]
                c_content = header_text + "\n" + batch_text
                c_spans = [
                    {"start": header_start, "end": header_end},
                    {"start": row_batch_start, "end": row_batch_end},
                ]
                chunks.append(
                    (
                        c_content,
                        row_batch_start,
                        row_batch_end,
                        0,
                        c_spans,
                    )
                )

        return chunks

    def split_group(
        self,
        group: BlockGroup,
        source_text: str,
    ) -> list[tuple[str, int, int, int, list[dict[str, int]] | None]]:
        """
        Split a BlockGroup into overlapping chunks if it exceeds chunk_size.

        Returns list of (content, start_index, end_index, overlap_units, source_spans).
        """
        content = group.content
        group_size = self.length_function(content)

        # Single atomic table that exceeds chunk_size
        if (
            len(group.blocks) == 1
            and group.blocks[0].block_type == "table"
            and group_size > self.chunk_size
        ):
            return self.split_table(group.blocks[0], source_text)

        # Group fits within chunk_size
        if group_size <= self.chunk_size:
            return [(content, group.start_index, group.end_index, 0, None)]

        # Select appropriate splitter
        is_code = (
            len(group.blocks) == 1 and group.blocks[0].block_type == "code"
        )
        splitter = self.code_splitter if is_code else self.text_splitter

        docs = splitter.create_documents(texts=[content])
        splits: list[tuple[str, int, int, int, list[dict[str, int]] | None]] = (
            []
        )

        for i, doc in enumerate(docs):
            doc_content = doc.page_content
            if not doc_content.strip():
                continue

            rel_start = doc.metadata.get("start_index", 0)
            chunk_start = group.start_index + rel_start
            chunk_end = chunk_start + len(doc_content)

            # Compute actual overlap with preceding chunk
            overlap_units = 0
            if i > 0 and splits:
                prev_content = splits[-1][0]
                max_check = min(len(prev_content), len(doc_content))
                for length in range(max_check, 0, -1):
                    if prev_content.endswith(doc_content[:length]):
                        overlap_units = self.length_function(
                            doc_content[:length]
                        )
                        break  # Properly inside the if block!

            splits.append(
                (doc_content, chunk_start, chunk_end, overlap_units, None)
            )

        return (
            splits
            if splits
            else [(content, group.start_index, group.end_index, 0, None)]
        )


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
        """Generate a deterministic 24-character SHA-256 chunk ID."""
        hash_input = f"{source}|{page_num}|{start_index}|{end_index}|{content}"
        return hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def finalize(
        raw_chunks: list[dict[str, Any]],
        source: str,
        base_metadata: dict[str, Any],
        min_chunk_size: int = 100,
    ) -> list[Chunk]:
        """Convert intermediate chunk specifications into finalized Chunk objects."""
        total = len(raw_chunks)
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

            chunk_len = len(content)

            metadata: dict[str, Any] = {
                **base_metadata,
                **item.get("metadata", {}),
                "page_num": page_num,
                "section_path": item.get("section_path", []),
                "block_types": item.get("block_types", []),
                "primary_block_type": item.get(
                    "primary_block_type", "generic"
                ),
                "has_heading": "heading" in item.get("block_types", []),
                "has_table": "table" in item.get("block_types", []),
                "has_code": "code" in item.get("block_types", []),
                "chunk_index": index,
                "total_chunks": total,
                "chunk_size": chunk_len,
                "word_count": len(content.split()),
                "overlap_units": item.get("overlap_units", 0),
                "is_small_chunk": chunk_len < min_chunk_size,
                "preview": (
                    content[:100] + "..." if len(content) > 100 else content
                ),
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
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if min_chunk_size < 0:
            raise ValueError("min_chunk_size cannot be negative")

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

    def preprocess(self, text: str) -> str:
        """Normalize text before chunking."""
        return self.normalizer.normalize(text, document_type=self.document_type)

    def _chunk_page_text(
        self,
        text: str,
        page_metadata: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Normalize, parse, aggregate, and split a single page of text."""
        normalized_text = self.preprocess(text)
        if not normalized_text:
            return []

        # 1. Parse into structural blocks with exact offsets in normalized text
        blocks = self.parser.parse(normalized_text)
        if not blocks:
            return []

        # Verify the invariant during execution
        for b in blocks:
            assert (
                normalized_text[b.start_index : b.end_index] == b.content
            ), f"Offset mismatch in block {b.block_type}"

        # 2. Aggregate small related blocks into contiguous BlockGroups
        groups = self.aggregator.aggregate(blocks, normalized_text)

        # 3. Split groups into overlapping chunks
        raw_chunks: list[dict[str, Any]] = []
        for group in groups:
            splits = self.splitter.split_group(group, normalized_text)
            b_types = group.block_types
            primary_type = (
                max(set(b_types), key=b_types.count) if b_types else "generic"
            )

            for content, start_idx, end_idx, overlap_units, spans in splits:
                if not content.strip():
                    continue

                raw_chunks.append(
                    {
                        "content": content,
                        "start_index": start_idx,
                        "end_index": end_idx,
                        "overlap_units": overlap_units,
                        "source_spans": spans,
                        "section_path": list(group.section_path),
                        "block_types": b_types,
                        "primary_block_type": primary_type,
                        "page_num": page_metadata.get("page_num", 1),
                        "metadata": dict(page_metadata),
                    }
                )

        return raw_chunks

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

        raw_chunks = self._chunk_page_text(text, metadata)
        if not raw_chunks:
            return []

        return ChunkFinalizer.finalize(
            raw_chunks=raw_chunks,
            source=source,
            base_metadata=metadata,
            min_chunk_size=self.min_chunk_size,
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
        if not result:
            return []

        pages = result.get("pages") or []
        if not pages and result.get("text"):
            pages = [{"page_num": 1, "text": result["text"]}]

        if not pages:
            return []

        file_path = str(result.get("file", ""))
        filename = Path(file_path).name if file_path else "unknown"
        doc_metadata = dict(result.get("metadata") or {})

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

        all_raw_chunks: list[dict[str, Any]] = []

        for page in pages:
            page_num = page.get("page_num", 1)
            raw_text = page.get("text") or ""
            if not raw_text.strip():
                continue

            page_meta = {**base_metadata, "page_num": page_num}
            for field_name in ("word_count", "block_count", "image_count"):
                val = page.get(field_name)
                if val is not None:
                    page_meta[f"page_{field_name}"] = val

            page_chunks = self._chunk_page_text(raw_text, page_meta)
            all_raw_chunks.extend(page_chunks)

        if not all_raw_chunks:
            return []

        return ChunkFinalizer.finalize(
            raw_chunks=all_raw_chunks,
            source=file_path,
            base_metadata=base_metadata,
            min_chunk_size=self.min_chunk_size,
        )


# ---------------------------------------------------------------------
# Document type detection helper
# ---------------------------------------------------------------------


def get_document_type(file_path: str | Path) -> str:
    """Infer the document type used for normalization and chunking."""
    suffix = Path(file_path).suffix.lower()
    mapping = {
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
    return mapping.get(suffix, "prose")
