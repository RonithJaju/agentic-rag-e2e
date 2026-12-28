"""Unit tests for text normalization, chunking pipeline, and batch data processing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

from agentic_rag_e2e.ingestion.chunking.chonk import (
    BlockAggregator,
    BlockParser,
    Chunk,
    ChunkFinalizer,
    RAGChunkingPipeline,
    TextNormalizer,
    get_document_type,
)
from agentic_rag_e2e.ingestion.data_processing import process_directory
from agentic_rag_e2e.ingestion.loaders.schemas import (
    ExtractionResult,
    make_page,
    normalize_metadata,
)


class TestTextNormalizer(unittest.TestCase):
    """Tests for TextNormalizer and individual normalization steps."""

    def setUp(self) -> None:
        self.normalizer = TextNormalizer()

    def test_unicode_normalization(self) -> None:
        ligatures = "The \ufb01le has \ufb02oating text."
        normalized = self.normalizer.normalize_unicode(ligatures)
        self.assertEqual(normalized, "The file has floating text.")

        text_with_spaces = "Hello\u00a0World\u200b!"
        self.assertEqual(
            self.normalizer.normalize_unicode(text_with_spaces), "Hello World!"
        )

    def test_clean_control_characters(self) -> None:
        text = "Page 1\x0cPage 2\x00with\ttab\nand newline"
        cleaned = self.normalizer.clean_control_characters(text)
        self.assertNotIn("\x00", cleaned)
        self.assertNotIn("\x0c", cleaned)
        self.assertIn("Page 1\n\nPage 2", cleaned)
        self.assertIn("with\ttab", cleaned)

    def test_dehyphenation(self) -> None:
        text = "This is an impor-\ntant docu-\nmentation."
        dehyphenated = self.normalizer.dehyphenate(text)
        self.assertEqual(dehyphenated, "This is an important documentation.")

    def test_bullet_standardization(self) -> None:
        bullets = "• Item one\n● Item two\n* Item three\n  ▪ Indented item"
        standardized = self.normalizer.standardize_bullets(bullets)
        expected = "- Item one\n- Item two\n- Item three\n- Indented item"
        self.assertEqual(standardized, expected)

    def test_quote_standardization(self) -> None:
        text = "\u201cSmart quotes\u201d and \u2018single quotes\u2019"
        standardized = self.normalizer.standardize_quotes(text)
        self.assertEqual(standardized, "\"Smart quotes\" and 'single quotes'")

        dashed = "em\u2014dash and en\u2013dash"
        self.assertEqual(self.normalizer.standardize_quotes(dashed), dashed)

    def test_standardize_whitespace_and_newlines(self) -> None:
        messy_text = "Line 1   with    multiple   spaces.\r\n\r\n\r\n\r\nLine 2.\r\n"
        standardized = self.normalizer.standardize_whitespace(messy_text)
        self.assertEqual(standardized, "Line 1 with multiple spaces.\n\nLine 2.")

    def test_chunker_preserves_literal_entities(self) -> None:
        pipeline = RAGChunkingPipeline(document_type="html")
        text = "A &amp; B"
        self.assertEqual(pipeline.chunk(text)[0].content, text)

    def test_full_normalize_pipeline_prose(self) -> None:
        messy = (
            "This is an impor-\ntant \ufb01le with \u201cquotes\u201d.\x0c"
            "• Bullet 1\n"
            "• Bullet 2\n\n\n\n"
            "Conclusion here."
        )
        cleaned = self.normalizer.normalize(messy, document_type="prose")
        expected = (
            'This is an important file with "quotes".\n\n'
            "- Bullet 1\n"
            "- Bullet 2\n\n"
            "Conclusion here."
        )
        self.assertEqual(cleaned, expected)


class TestStructuralParsingAndInvariants(unittest.TestCase):
    """Tests guaranteeing the critical invariant: text[start:end] == block.content."""

    def test_exact_offsets_invariant(self) -> None:
        parser = BlockParser()
        text = (
            "OVERVIEW OF STEPS\n"
            "--------------------------------------------------------------------------------\n"
            "1. Introduction\n"
            "This is the first paragraph.\n"
            "    Indented continuation line.\n\n"
            "### Table 1: Benchmark\n"
            "| Model | Score |\n"
            "|---|---|\n"
            "| Qwen | 0.95 |\n\n"
            "2. Implementation Details\n"
            "```python\n"
            "def run():\n"
            "    return True\n"
            "```\n\n"
            "- Item 1\n"
            "  continuation\n"
            "- Item 2"
        )
        blocks = parser.parse(text)
        self.assertGreater(len(blocks), 4)

        for b in blocks:
            # Check the invariant
            self.assertEqual(
                text[b.start_index : b.end_index],
                b.content,
                f"Invariant failed for block {b.block_type}",
            )

    def test_code_fences_tilde_and_backtick(self) -> None:
        parser = BlockParser()
        text = "```python\nprint('hello')\n```\n\n~~~bash\necho test\n~~~"
        blocks = parser.parse(text)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].block_type, "code")
        self.assertEqual(blocks[1].block_type, "code")
        for b in blocks:
            self.assertEqual(text[b.start_index : b.end_index], b.content)

    def test_section_path_hierarchy(self) -> None:
        parser = BlockParser()
        text = (
            "# Main Title\n"
            "## Subsection A\n"
            "Paragraph A.\n\n"
            "### Deep Sub B\n"
            "Paragraph B."
        )
        blocks = parser.parse(text)
        para_a = next(b for b in blocks if "Paragraph A" in b.content)
        self.assertEqual(para_a.section_path, ["Main Title", "Subsection A"])

        para_b = next(b for b in blocks if "Paragraph B" in b.content)
        self.assertEqual(
            para_b.section_path,
            ["Main Title", "Subsection A", "Deep Sub B"],
        )

    def test_heading_combines_with_table_and_code(self) -> None:
        parser = BlockParser()
        aggregator = BlockAggregator(max_size=500)
        text = "### Table 1: Results\n| Metric | Val |\n|---|---|\n| Acc | 0.9 |"
        blocks = parser.parse(text)
        groups = aggregator.aggregate(blocks, text)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].block_types, ["heading", "table"])
        self.assertEqual(
            text[groups[0].start_index : groups[0].end_index], groups[0].content
        )

    def test_paragraph_boundaries_and_skipped_heading_levels(self) -> None:
        text = (
            "# Main\nintro\n### Detail\ntext\nTitle\n---\nbody\n- item\n  continuation"
        )
        blocks = BlockParser().parse(text)
        self.assertEqual(
            [block.content for block in blocks],
            [
                "# Main",
                "intro",
                "### Detail",
                "text",
                "Title\n---",
                "body",
                "- item\n  continuation",
            ],
        )
        self.assertEqual(blocks[3].section_path, ["Main", "Detail"])
        self.assertEqual(blocks[-1].section_path, ["Title"])

    def test_table_splitting_provenance_spans(self) -> None:
        table_text = (
            "| Metric | Description | Threshold |\n"
            "|---|---|---|\n"
            "| Accuracy | Correct predictions ratio across all dataset samples | 0.90 |\n"
            "| Precision | True positives divided by all predicted positive cases | 0.85 |\n"
            "| Recall | True positives divided by all actual positive cases | 0.80 |\n"
            "| F1-Score | Harmonic mean of precision and recall for balanced eval | 0.82 |\n"
        )
        pipeline = RAGChunkingPipeline(chunk_size=160, chunk_overlap=30)
        chunks = pipeline.chunk(table_text)
        self.assertGreater(len(chunks), 1)

        # Every chunk should have the table header repeated
        for i, c in enumerate(chunks):
            self.assertEqual(c.metadata["table_id"], chunks[0].metadata["table_id"])
            self.assertEqual(c.metadata["table_part"], i + 1)
            self.assertEqual(c.metadata["table_total_parts"], len(chunks))
            self.assertIn("| Metric | Description | Threshold |", c.content)
            spans = c.metadata.get("source_spans")
            self.assertIsNotNone(spans)
            self.assertEqual(
                "\n".join(table_text[s["start"] : s["end"]] for s in spans), c.content
            )
            if i == 0:
                # Chunk 1 is contiguous
                self.assertEqual(len(spans), 1)
                self.assertEqual(
                    table_text[spans[0]["start"] : spans[0]["end"]],
                    c.content,
                )
            else:
                # Chunk 2+ has header span and row span
                self.assertEqual(len(spans), 2)
                h_span = spans[0]
                r_span = spans[1]
                self.assertIn("Threshold", table_text[h_span["start"] : h_span["end"]])
                self.assertGreater(r_span["end"], r_span["start"])

    def test_table_ids_are_stable_and_scoped_to_source_page_and_offset(self) -> None:
        table = "| A | B |\n|---|---|\n| a | b |\n| c | d |"
        pipeline = RAGChunkingPipeline(chunk_size=30, chunk_overlap=0)
        result: ExtractionResult = {
            "file": "one.pdf",
            "pages": [make_page(1, table + "\n\n" + table), make_page(2, table)],
        }
        chunks = pipeline.chunk_extraction_result(result)
        ids = [c.metadata["table_id"] for c in chunks]
        self.assertEqual([c.metadata["table_part"] for c in chunks], [1, 2] * 3)
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(
            ids,
            [c.metadata["table_id"] for c in pipeline.chunk_extraction_result(result)],
        )
        result["file"] = "two.pdf"
        self.assertNotIn(
            pipeline.chunk_extraction_result(result)[0].metadata["table_id"], ids
        )
        whole = RAGChunkingPipeline().chunk(table)[0]
        self.assertTrue(whole.metadata["has_table"])
        self.assertNotIn("table_id", whole.metadata)


class TestRAGChunkingPipeline(unittest.TestCase):
    """Tests for RAGChunkingPipeline chunk generation, IDs, merging, and metadata."""

    def test_parameter_validation(self) -> None:
        with self.assertRaises(ValueError):
            RAGChunkingPipeline(chunk_size=0)
        with self.assertRaises(ValueError):
            RAGChunkingPipeline(chunk_overlap=-1)
        with self.assertRaises(ValueError):
            RAGChunkingPipeline(chunk_size=100, chunk_overlap=100)
        with self.assertRaises(ValueError):
            RAGChunkingPipeline(chunk_size=100, chunk_overlap=150)
        with self.assertRaises(ValueError):
            RAGChunkingPipeline(min_chunk_size=-5)

    def test_document_type_detection(self) -> None:
        self.assertEqual(get_document_type("file.html"), "html")
        self.assertEqual(get_document_type("doc.htm"), "html")
        self.assertEqual(get_document_type("notes.md"), "markdown")
        self.assertEqual(get_document_type("script.py"), "code")
        self.assertEqual(get_document_type("document.pdf"), "prose")
        self.assertEqual(get_document_type("data.txt"), "prose")
        self.assertEqual(get_document_type("report.docx"), "prose")

    def test_chunk_raw_text(self) -> None:
        pipeline = RAGChunkingPipeline(
            chunk_size=200,
            chunk_overlap=40,
            min_chunk_size=30,
            document_type="prose",
        )
        text = (
            "Artificial intelligence is transforming every modern industry. "
            "Machine learning algorithms detect patterns in massive datasets. "
            "Deep neural networks enable breakthroughs in computer vision and NLP. "
            "Retrieval-augmented generation grounds language models in external facts. "
            "By retrieving relevant documents, hallucinations are significantly reduced."
        )
        chunks = pipeline.chunk(text, source_metadata={"source": "ai_overview.txt"})

        self.assertGreater(len(chunks), 1)
        for i, chunk in enumerate(chunks):
            self.assertIsInstance(chunk, Chunk)
            self.assertEqual(chunk.metadata["source"], "ai_overview.txt")
            self.assertEqual(chunk.metadata["chunk_index"], i)
            self.assertEqual(chunk.metadata["total_chunks"], len(chunks))
            self.assertEqual(chunk.metadata["chunk_size"], len(chunk.content))
            self.assertGreater(len(chunk.chunk_id), 0)
            self.assertEqual(chunk.end_index - chunk.start_index, len(chunk.content))
            self.assertIn("preview", chunk.metadata)
            self.assertIn("overlap_units", chunk.metadata)

    def test_deterministic_chunk_ids(self) -> None:
        pipeline = RAGChunkingPipeline(chunk_size=150, chunk_overlap=20)
        text = "This is a deterministic chunking test string for verification."
        chunks1 = pipeline.chunk(text, source_metadata={"source": "test.txt"})
        chunks2 = pipeline.chunk(text, source_metadata={"source": "test.txt"})

        self.assertEqual(len(chunks1), len(chunks2))
        for c1, c2 in zip(chunks1, chunks2):
            self.assertEqual(c1.chunk_id, c2.chunk_id)
            self.assertEqual(str(UUID(c1.chunk_id)), c1.chunk_id)
            self.assertEqual(UUID(c1.chunk_id).version, 5)
            self.assertEqual(c1.content, c2.content)

    def test_chunk_ids_distinguish_content_and_provenance(self) -> None:
        original_id = ChunkFinalizer.generate_chunk_id(
            "Example text", "test.txt", 0, 12, 1
        )
        for args in (
            ("Changed text", "test.txt", 0, 12, 1),
            ("Example text", "other.txt", 0, 12, 1),
            ("Example text", "test.txt", 1, 12, 1),
            ("Example text", "test.txt", 0, 13, 1),
            ("Example text", "test.txt", 0, 12, 2),
        ):
            with self.subTest(args=args):
                self.assertNotEqual(
                    original_id, ChunkFinalizer.generate_chunk_id(*args)
                )

    def test_chunk_extraction_result(self) -> None:
        pipeline = RAGChunkingPipeline(
            chunk_size=150, chunk_overlap=20, min_chunk_size=30
        )
        result: ExtractionResult = {
            "file": "test_guide.pdf",
            "extractor": "pymupdf",
            "pages": [
                make_page(1, "First page discusses data ingestion.", block_count=1),
                make_page(2, "Second page describes vector stores.", block_count=1),
            ],
            "metadata": normalize_metadata(
                {"title": "Test Guide", "author": "DeepMind"}, format="PDF"
            ),
        }

        chunks = pipeline.chunk_extraction_result(result)
        self.assertEqual([c.metadata["page_num"] for c in chunks], [1, 2])
        self.assertEqual(
            [c.content for c in chunks], [p["text"] for p in result["pages"]]
        )

        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata["source"], "test_guide.pdf")
            self.assertEqual(chunk.metadata["filename"], "test_guide.pdf")
            self.assertEqual(chunk.metadata["extractor"], "pymupdf")
            self.assertEqual(chunk.metadata["title"], "Test Guide")
            self.assertEqual(chunk.metadata["author"], "DeepMind")
            self.assertEqual(chunk.metadata["chunk_index"], i)
            self.assertEqual(chunk.metadata["total_chunks"], len(chunks))
            self.assertEqual(chunk.metadata["page_block_count"], 1)

    def test_empty_or_failed_extraction_result(self) -> None:
        pipeline = RAGChunkingPipeline()
        self.assertEqual(pipeline.chunk(""), [])
        self.assertEqual(pipeline.chunk_extraction_result({}), [])
        self.assertEqual(pipeline.chunk_extraction_result({"text": "No pages"}), [])
        self.assertEqual(
            pipeline.chunk_extraction_result({"error": "Failed", "pages": []}), []
        )

    def test_identical_text_does_not_imply_overlap(self) -> None:
        pipeline = RAGChunkingPipeline(chunk_size=10, chunk_overlap=0)
        chunks = pipeline.chunk("a" * 20)
        self.assertEqual([c.start_index for c in chunks], [0, 10])
        self.assertEqual([c.metadata["overlap_units"] for c in chunks], [0, 0])

    def test_trimmed_windows_can_share_a_start_offset(self) -> None:
        pipeline = RAGChunkingPipeline(chunk_size=7, chunk_overlap=6)
        text = "first. fooxyzfoo"
        chunks = pipeline.chunk(text)
        self.assertEqual(chunks[-1].end_index, len(text))
        for chunk in chunks:
            self.assertEqual(text[chunk.start_index : chunk.end_index], chunk.content)

    def test_word_overlap_uses_character_offsets(self) -> None:
        pipeline = RAGChunkingPipeline(
            chunk_size=5,
            chunk_overlap=2,
            min_chunk_size=5,
            length_function=lambda s: len(s.split()),
        )
        text = "first second third fourth fifth sixth seventh eighth"
        chunks = pipeline.chunk(text)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1].start_index, text.index("fourth"))
        self.assertEqual(chunks[1].metadata["overlap_units"], 2)
        self.assertEqual([c.metadata["chunk_size"] for c in chunks], [5, 5])
        short = pipeline.chunk_extraction_result({"pages": [{"text": "two words"}]})
        self.assertEqual(short[0].metadata["chunk_size"], 2)
        self.assertTrue(short[0].metadata["is_small_chunk"])
        for chunk in chunks:
            self.assertEqual(text[chunk.start_index : chunk.end_index], chunk.content)

    def test_overlap_preserves_boundary_context(self) -> None:
        pipeline = RAGChunkingPipeline(
            chunk_size=100, chunk_overlap=40, min_chunk_size=10
        )
        sentences = [f"Sentence {i} provides important context." for i in range(10)]
        text = " ".join(sentences)

        chunks = pipeline.chunk(text)
        self.assertGreaterEqual(len(chunks), 2, "Expected multiple chunks")

        for i in range(len(chunks) - 1):
            overlap_chars = chunks[i].end_index - chunks[i + 1].start_index
            self.assertGreater(
                overlap_chars,
                0,
                f"Chunks {i} and {i + 1} should overlap, but "
                f"end={chunks[i].end_index}, start={chunks[i + 1].start_index}",
            )


class TestDataProcessing(unittest.TestCase):
    """Integration tests for batch file processing and directory handling."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.dir_path = Path(self.temp_dir.name)

    def test_extraction_failure_logged_once_and_batch_continues(self) -> None:
        (self.dir_path / "bad.pdf").write_bytes(b"not a PDF")
        (self.dir_path / "empty.txt").touch()
        (self.dir_path / "good.txt").write_text("Still processed.", encoding="utf-8")
        with self.assertLogs(
            "agentic_rag_e2e.ingestion.data_processing", "INFO"
        ) as logs:
            chunks = process_directory(self.dir_path, max_workers=1)
        self.assertEqual([c.content for c in chunks], ["Still processed."])
        errors = [r for r in logs.records if r.levelname == "ERROR"]
        self.assertEqual(len(errors), 1)
        self.assertIn("bad.pdf", errors[0].getMessage())
        self.assertIsNotNone(errors[0].exc_info)
        self.assertIn("2/3 successful, 1 failed", logs.output[-1])

    def test_save_failure_logged_once_and_temp_file_removed(self) -> None:
        (self.dir_path / "sample.txt").write_text("Some text.", encoding="utf-8")
        output = self.dir_path / "output"
        (output / "sample.txt.chunks.json").mkdir(parents=True)
        with self.assertLogs(
            "agentic_rag_e2e.ingestion.data_processing", "ERROR"
        ) as logs:
            chunks = process_directory(self.dir_path, output)
        self.assertEqual(len(logs.records), 1)
        self.assertIn("Failed to save chunks", logs.output[0])
        self.assertFalse((output / "sample.txt.chunks.json.tmp").exists())
        self.assertEqual(chunks, [])

    def test_process_directory(self) -> None:
        file1 = self.dir_path / "doc1.txt"
        file1.write_text(
            "First document discussing distributed chunking pipelines.",
            encoding="utf-8",
        )

        file2 = self.dir_path / "doc2.html"
        file2.write_text(
            "<html><body><p>Second document with HTML paragraph.</p></body></html>",
            encoding="utf-8",
        )

        out_dir = self.dir_path / "processed"
        all_chunks = process_directory(
            dir_path=self.dir_path,
            output_dir=out_dir,
            max_workers=1,
            chunk_size=150,
            chunk_overlap=20,
        )

        self.assertGreater(len(all_chunks), 0)
        for path in (file1, file2):
            saved = (out_dir / f"{path.name}.chunks.json").read_text(encoding="utf-8")
            expected = [
                c.to_dict() for c in all_chunks if c.metadata["filename"] == path.name
            ]
            self.assertEqual(json.loads(saved), expected)

    def test_loaded_html_and_source_code_keep_literal_content(self) -> None:
        (self.dir_path / "a.html").write_text(
            "<p>&amp;lt;tag&amp;gt;</p>", encoding="utf-8"
        )
        code = '    value = """\uff21\n\n\n    # comment\n    """\n'
        (self.dir_path / "b.py").write_text(code, encoding="utf-8")
        html, source = process_directory(self.dir_path, max_workers=1)
        self.assertEqual(html.content, "&lt;tag&gt;")
        self.assertEqual(source.content, code)
        self.assertEqual(source.metadata["block_types"], ["code"])

    def test_adjacent_html_tables_keep_distinct_parts_and_captions(self) -> None:
        table = (
            "<table><caption>Results</caption><tr><th>Name</th><th>Value</th></tr>"
            "<tr><td>A &amp; B</td><td>1</td></tr>"
            "<tr><td>C | D</td><td>2</td></tr></table>"
        )
        (self.dir_path / "tables.html").write_text(
            "<p>Before.</p>"
            + table
            + table.replace("<caption>Results</caption>", "")
            + "<p>After.</p>",
            encoding="utf-8",
        )
        chunks = process_directory(self.dir_path, chunk_size=48, chunk_overlap=0)
        parts = [c for c in chunks if c.metadata["has_table"]]
        self.assertEqual([c.metadata["table_part"] for c in parts], [1, 2, 1, 2])
        self.assertNotEqual(
            parts[0].metadata["table_id"], parts[2].metadata["table_id"]
        )
        self.assertIn("| A & B | 1 |", parts[0].content)
        self.assertIn(r"| C \| D | 2 |", parts[1].content)
        self.assertIn("Results", chunks[0].content)
        self.assertEqual(chunks[-1].content, "After.")

    def test_count_only_matches_saved_chunks_without_finalizing(self) -> None:
        (self.dir_path / "doc.html").write_text(
            "<p>Text &amp;lt; more.</p>" * 100, encoding="utf-8"
        )
        (self.dir_path / "empty.txt").touch()
        count = len(process_directory(self.dir_path, max_workers=1))
        self.assertGreater(count, 1)
        with (
            patch.object(RAGChunkingPipeline, "chunk_extraction_result") as build,
            self.assertLogs(
                "agentic_rag_e2e.ingestion.data_processing", "INFO"
            ) as logs,
        ):
            process_directory(self.dir_path, max_workers=1, collect_chunks=False)
        build.assert_not_called()
        self.assertIn(
            f"2/2 successful, 0 failed, {count} chunks generated", logs.output[-1]
        )

    def test_save_without_collecting_preserves_output_and_counts(self) -> None:
        (self.dir_path / "input.txt").write_text("Document body.", encoding="utf-8")
        output = self.dir_path / "output"
        expected = process_directory(self.dir_path)
        with self.assertLogs(
            "agentic_rag_e2e.ingestion.data_processing", "INFO"
        ) as logs:
            result = process_directory(self.dir_path, output, collect_chunks=False)
        self.assertEqual(result, [])
        self.assertIn("1 chunks generated", logs.output[-1])
        saved = (output / "input.txt.chunks.json").read_text(encoding="utf-8")
        self.assertEqual(json.loads(saved), [chunk.to_dict() for chunk in expected])

    def test_process_directory_missing(self) -> None:
        with self.assertRaises(FileNotFoundError):
            process_directory(dir_path=self.dir_path / "nonexistent")

    def test_process_directory_empty(self) -> None:
        result = process_directory(dir_path=self.dir_path)
        self.assertEqual(result, [])

    def test_unsupported_file_type_skipped(self) -> None:
        (self.dir_path / "data.csv").write_text("a,b,c", encoding="utf-8")
        (self.dir_path / "notes.txt").write_text(
            "Some actual text content here.", encoding="utf-8"
        )
        result = process_directory(dir_path=self.dir_path, max_workers=1)
        sources = {c.metadata.get("filename") for c in result}
        self.assertIn("notes.txt", sources)
        self.assertNotIn("data.csv", sources)


if __name__ == "__main__":
    unittest.main()
