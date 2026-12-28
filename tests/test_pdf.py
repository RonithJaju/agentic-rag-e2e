import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import logfire
import pymupdf
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agentic_rag_e2e.ingestion.chunking import RAGChunkingPipeline
from agentic_rag_e2e.observability import install_auto_tracing

install_auto_tracing()
from agentic_rag_e2e.ingestion.loaders import pdf


def span_name(function: str) -> str:
    return f"Calling {pdf.__name__}.{function}"


class PDFObservabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exporter = InMemorySpanExporter()
        logfire.configure(
            send_to_logfire=False,
            console=False,
            metrics=False,
            additional_span_processors=[SimpleSpanProcessor(cls.exporter)],
        )

    def setUp(self) -> None:
        self.exporter.clear()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "document.pdf"

    def create_pdf(self) -> None:
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((72, 72), "A PDF for extraction tests.")
            document.save(self.path)

    def span(self, name: str) -> ReadableSpan:
        spans = self.exporter.get_finished_spans()
        matches = [span for span in spans if span.name == name]
        self.assertEqual(len(matches), 1, name)
        return matches[0]

    def test_primary_success_has_timed_child_span_without_document_attributes(
        self,
    ) -> None:
        self.create_pdf()

        result = pdf.extract_text_from_pdf(self.path, count_images=True)

        self.assertEqual(result["extractor"], "pymupdf")
        self.assertEqual(result["total_pages"], 1)
        self.assertIn("A PDF for extraction tests.", result["pages"][0]["text"])
        parent = self.span(span_name("extract_text_from_pdf"))
        child = self.span(span_name("extract_with_pymupdf"))
        assert parent.context is not None
        assert child.parent is not None
        self.assertEqual(child.parent.span_id, parent.context.span_id)
        self.assertNotEqual(parent.status.status_code, StatusCode.ERROR)
        self.assertGreater(child.end_time, child.start_time)
        for span in (parent, child):
            self.assertNotIn("pdf_path", span.attributes)
            self.assertNotIn("pages", span.attributes)

    def test_pdf_tables_preserve_rows_once_and_keep_surrounding_text(self) -> None:
        with pymupdf.open() as document:
            page = document.new_page()
            page.insert_text((50, 70), "Before.")
            page.insert_text((300, 120), "Beside.")
            page.insert_text((50, 220), "After.")
            for x in (50, 150, 250):
                page.draw_line((x, 100), (x, 190))
            for y in (100, 130, 160, 190):
                page.draw_line((50, y), (250, y))
            for i, value in enumerate(("Name", "Value", "Alice", "100", "Bob", "200")):
                page.insert_text((60 + 100 * (i % 2), 120 + 30 * (i // 2)), value)
            document.save(self.path)

        pipeline = RAGChunkingPipeline(chunk_size=45, chunk_overlap=0)
        for extractor in (pdf.extract_with_pymupdf, pdf.extract_with_pdfplumber):
            with self.subTest(extractor=extractor.__name__):
                result = extractor(self.path)
                text = result["pages"][0]["text"]
                for word in ("Before.", "Beside.", "After.", "Alice", "Bob"):
                    self.assertEqual(text.count(word), 1, text)
                chunks = pipeline.chunk_extraction_result(result)
                parts = [c for c in chunks if c.metadata["has_table"]]
                self.assertEqual([c.metadata["table_part"] for c in parts], [1, 2])
                self.assertTrue(
                    all(c.content.startswith("| Name | Value |") for c in parts)
                )

    def test_both_pdf_extractors_normalize_document_metadata(self) -> None:
        expected = {
            "title": "Annual Report",
            "author": "Jane Doe",
            "subject": "Financials",
            "keywords": "finance, Q4",
            "creator": "Report builder",
            "producer": "PDF generator",
            "creationDate": "D:20261117120000Z",
            "modDate": "D:20261117123000Z",
        }
        with pymupdf.open() as document:
            document.new_page().insert_text((72, 72), "Report body")
            document.set_metadata(expected)
            document.save(self.path)

        for extractor in (pdf.extract_with_pymupdf, pdf.extract_with_pdfplumber):
            with self.subTest(extractor=extractor.__name__):
                result = extractor(self.path)

                metadata = result["metadata"]
                self.assertEqual(
                    set(metadata), set(expected) | {"format", "trapped", "encryption"}
                )
                for field, value in expected.items():
                    self.assertEqual(metadata[field], value)
                self.assertTrue(metadata["format"].startswith("PDF"))
                self.assertIsNone(metadata["encryption"])
                self.assertEqual(result["pages"][0]["text"], "Report body")

    def test_fallback_records_failure_and_image_count_limitation(self) -> None:
        self.create_pdf()

        with patch.object(pymupdf, "open", side_effect=RuntimeError("primary failed")):
            result = pdf.extract_text_from_pdf(self.path, count_images=True)

        self.assertEqual(result["extractor"], "pdfplumber")
        self.assertIsNone(result["pages"][0]["block_count"])
        self.assertIsNone(result["image_count"])
        parent = self.span(span_name("extract_text_from_pdf"))
        primary = self.span(span_name("extract_with_pymupdf"))
        fallback = self.span(span_name("extract_with_pdfplumber"))
        self.assertNotEqual(parent.status.status_code, StatusCode.ERROR)
        self.assertEqual(primary.status.status_code, StatusCode.ERROR)
        self.assertTrue(primary.events)
        self.assertEqual(fallback.parent.span_id, parent.context.span_id)
        self.span("Primary PDF extractor failed; attempting fallback")
        self.span("Image resource counting unavailable in pdfplumber fallback")

    def test_terminal_failures_are_recorded_without_changing_error_results(
        self,
    ) -> None:
        for use_fallback in (False, True):
            with self.subTest(use_fallback=use_fallback):
                self.exporter.clear()

                result = pdf.extract_text_from_pdf(self.path, use_fallback=use_fallback)

                self.assertIn("error", result)
                self.assertEqual(
                    set(result["errors"]),
                    {"pymupdf", "pdfplumber"} if use_fallback else {"pymupdf"},
                )
                parent = self.span(span_name("extract_text_from_pdf"))
                self.assertNotEqual(parent.status.status_code, StatusCode.ERROR)
                message = (
                    "Both PDF extraction methods failed"
                    if use_fallback
                    else "PDF extraction failed; fallback disabled"
                )
                error = self.span(message)
                self.assertEqual(error.attributes["logfire.level_num"], 17)
                self.assertTrue(error.events)
                self.assertEqual(error.parent.span_id, parent.context.span_id)

    def test_process_directory_traces_pdf_workers_and_preserves_order(self) -> None:
        inputs = Path(self.directory.name) / "inputs"
        inputs.mkdir()
        self.path = inputs / "document.pdf"
        self.create_pdf()
        (inputs / "another.txt").write_text("First document.", encoding="utf-8")
        runner = Path(self.directory.name) / "run_batch.py"
        runner.write_text(
            textwrap.dedent(
                """\
                import logging
                import sys

                import logfire

                from agentic_rag_e2e.ingestion.data_processing import process_directory

                if __name__ == "__main__":
                    logging.basicConfig(level=logging.INFO)
                    logfire.configure(
                        send_to_logfire=False,
                        console=logfire.ConsoleOptions(
                            colors="never",
                            span_style="indented",
                            include_timestamps=False,
                        ),
                        metrics=False,
                    )
                    chunks = process_directory(sys.argv[1], max_workers=2)
                    assert [c.metadata["filename"] for c in chunks] == [
                        "another.txt", "document.pdf"
                    ]
                    assert chunks[1].metadata["extractor"] == "pymupdf"
                    logfire.force_flush()
                """
            ),
            encoding="utf-8",
        )
        environment = os.environ.copy()
        environment["LOGFIRE_SEND_TO_LOGFIRE"] = "false"
        environment["COLUMNS"] = "240"

        completed = subprocess.run(
            [sys.executable, str(runner), str(inputs)],
            capture_output=True,
            text=True,
            timeout=60,
            env=environment,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        output = completed.stdout + completed.stderr
        self.assertIn("2/2 successful, 0 failed, 2 chunks generated", output)
        self.assertIn(span_name("extract_text_from_pdf"), output)
        self.assertIn(span_name("extract_with_pymupdf"), output)
        self.assertNotIn("cannot be pickled", output)


if __name__ == "__main__":
    unittest.main()
