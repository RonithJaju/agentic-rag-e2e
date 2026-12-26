"""Unit tests for text normalization, chunking pipeline, and batch data processing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agentic_rag_e2e.observability import install_auto_tracing

install_auto_tracing()

from agentic_rag_e2e.ingestion.chunking.chonk import (
    BlockAggregator,
    BlockParser,
    Chunk,
    RAGChunkingPipeline,
    TextNormalizer,
    get_document_type,
    normalize_text,
)
from agentic_rag_e2e.ingestion.data_processing import (
    ProcessingTask,
    _batch_process_file,
    process_directory,
)
from agentic_rag_e2e.ingestion.loaders.schemas import (
    ExtractionResult,
    PageData,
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

    def test_unescape_html_entities(self) -> None:
        raw_html = "AT&amp;T &quot;quoted&quot; &lt;tag&gt; and &#39;apostrophe&#39;"
        unescaped = self.normalizer.unescape_html_entities(raw_html)
        self.assertEqual(unescaped, 'AT&T "quoted" <tag> and \'apostrophe\'')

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
        self.assertEqual(standardized, '"Smart quotes" and \'single quotes\'')

        dashed = "em\u2014dash and en\u2013dash"
        self.assertEqual(self.normalizer.standardize_quotes(dashed), dashed)

    def test_standardize_whitespace_and_newlines(self) -> None:
        messy_text = "Line 1   with    multiple   spaces.\r\n\r\n\r\n\r\nLine 2.\r\n"
        standardized = self.normalizer.standardize_whitespace(messy_text)
        self.assertEqual(standardized, "Line 1 with multiple spaces.\n\nLine 2.")

    def test_html_entities_only_unescaped_for_html_documents(self) -> None:
        text_with_entities = "A &amp; B"
        prose_result = self.normalizer.normalize(
            text_with_entities, document_type="prose"
        )
        self.assertEqual(prose_result, "A &amp; B")

        html_result = self.normalizer.normalize(
            text_with_entities, document_type="html"
        )
        self.assertEqual(html_result, "A & B")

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

    def test_full_normalize_pipeline_html(self) -> None:
        messy = "&lt;Header&gt;\r\n&amp; some content"
        cleaned = self.normalizer.normalize(messy, document_type="html")
        self.assertEqual(cleaned, "<Header>\n& some content")

    def test_convenience_helper(self) -> None:
        result = normalize_text("  A   B  \r\n")
        self.assertEqual(result, "A B")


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
        text = (
            "```python\nprint('hello')\n```\n\n"
            "~~~bash\necho test\n~~~"
        )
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
        text = (
            "### Table 1: Results\n"
            "| Metric | Val |\n"
            "|---|---|\n"
            "| Acc | 0.9 |"
        )
        blocks = parser.parse(text)
        groups = aggregator.aggregate(blocks, text)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0].block_types, ["heading", "table"])
        self.assertEqual(text[groups[0].start_index : groups[0].end_index], groups[0].content)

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
            self.assertIn("| Metric | Description | Threshold |", c.content)
            spans = c.metadata.get("source_spans")
            self.assertIsNotNone(spans)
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
            self.assertEqual(c1.content, c2.content)

    def test_chunk_extraction_result(self) -> None:
        pipeline = RAGChunkingPipeline(
            chunk_size=150, chunk_overlap=20, min_chunk_size=30
        )
        pages: list[PageData] = [
            {
                "page_num": 1,
                "text": "First page discusses system introduction and data ingestion pipeline.",
                "word_count": 9,
                "block_count": 1,
                "image_count": None,
            },
            {
                "page_num": 2,
                "text": "Second page details vector stores, embedding models, and query routing.",
                "word_count": 9,
                "block_count": 1,
                "image_count": None,
            },
        ]
        result: ExtractionResult = {
            "file": "test_guide.pdf",
            "extractor": "pymupdf",
            "total_pages": 2,
            "pages": pages,
            "metadata": normalize_metadata(
                {"title": "Test Guide", "author": "DeepMind"}, format="PDF"
            ),
            "image_count": None,
            "extraction_time_s": 0.05,
        }

        chunks = pipeline.chunk_extraction_result(result)
        self.assertGreater(len(chunks), 0)

        for i, chunk in enumerate(chunks):
            self.assertEqual(chunk.metadata["source"], "test_guide.pdf")
            self.assertEqual(chunk.metadata["filename"], "test_guide.pdf")
            self.assertEqual(chunk.metadata["extractor"], "pymupdf")
            self.assertEqual(chunk.metadata["title"], "Test Guide")
            self.assertEqual(chunk.metadata["author"], "DeepMind")
            self.assertEqual(chunk.metadata["chunk_index"], i)
            self.assertEqual(chunk.metadata["total_chunks"], len(chunks))
            self.assertIn("page_num", chunk.metadata)

    def test_pages_chunked_independently(self) -> None:
        pipeline = RAGChunkingPipeline(
            chunk_size=500, chunk_overlap=50, min_chunk_size=10
        )
        result: ExtractionResult = {
            "file": "multi_page.pdf",
            "extractor": "pymupdf",
            "total_pages": 2,
            "pages": [
                {
                    "page_num": 1,
                    "text": "Page one content that is fairly short.",
                    "word_count": 7,
                    "block_count": 1,
                    "image_count": None,
                },
                {
                    "page_num": 2,
                    "text": "Page two content that is also short.",
                    "word_count": 7,
                    "block_count": 1,
                    "image_count": None,
                },
            ],
            "metadata": normalize_metadata(format="PDF"),
            "image_count": None,
            "extraction_time_s": 0.01,
        }
        chunks = pipeline.chunk_extraction_result(result)
        page_nums = [c.metadata["page_num"] for c in chunks]
        for pn in page_nums:
            self.assertIn(pn, (1, 2))

    def test_empty_or_failed_extraction_result(self) -> None:
        pipeline = RAGChunkingPipeline()
        self.assertEqual(pipeline.chunk(""), [])
        self.assertEqual(pipeline.chunk_extraction_result({}), [])
        self.assertEqual(
            pipeline.chunk_extraction_result({"error": "Failed", "pages": []}), []
        )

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

    def test_batch_process_file_with_txt(self) -> None:
        file_path = self.dir_path / "sample.txt"
        file_path.write_text(
            "Introduction to RAG\n\n"
            "Retrieval-augmented generation enhances LLMs with factual context.",
            encoding="utf-8",
        )

        out_dir = self.dir_path / "output_chunks"
        task = ProcessingTask(
            file_path=str(file_path),
            output_dir=str(out_dir),
            chunk_size=200,
            chunk_overlap=30,
            min_chunk_size=20,
        )
        _file_result, chunks, error = _batch_process_file(task)

        self.assertIsNone(error, f"Processing failed: {error}")
        self.assertGreater(len(chunks), 0)

        expected_output = out_dir / "sample.txt.chunks.json"
        self.assertTrue(expected_output.exists())

        data = json.loads(expected_output.read_text(encoding="utf-8"))
        self.assertEqual(len(data), len(chunks))
        self.assertEqual(data[0]["content"], chunks[0].content)

    def test_batch_process_file_reports_saving_failure(self) -> None:
        """Saving failures return an error rather than silently reporting success."""
        file_path = self.dir_path / "sample.txt"
        file_path.write_text("Some text.", encoding="utf-8")

        # Create a file where a directory should be, causing mkdir or save to fail
        blocking_file = self.dir_path / "blocked"
        blocking_file.write_text("I am a file, not a directory", encoding="utf-8")

        task = ProcessingTask(
            file_path=str(file_path),
            output_dir=str(blocking_file / "subfolder"),
            chunk_size=100,
            chunk_overlap=20,
            min_chunk_size=10,
        )
        _, chunks, error = _batch_process_file(task)
        self.assertIsNotNone(error)
        self.assertIn("Failed to save chunks", error)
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
        self.assertTrue((out_dir / "doc1.txt.chunks.json").exists())
        self.assertTrue((out_dir / "doc2.html.chunks.json").exists())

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
