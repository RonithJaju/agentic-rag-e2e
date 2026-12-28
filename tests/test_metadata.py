import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentic_rag_e2e.ingestion.loaders import html, office, schemas, text


class MetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def assert_metadata_shape(self, metadata: dict) -> None:
        self.assertEqual(
            set(metadata),
            {
                "format",
                "title",
                "author",
                "subject",
                "keywords",
                "creator",
                "producer",
                "creationDate",
                "modDate",
                "trapped",
                "encryption",
            },
        )
        self.assertTrue(
            all(value is None or isinstance(value, str) for value in metadata.values())
        )
        json.dumps(metadata)

    def test_missing_files_report_the_failing_loader_without_pages(self) -> None:
        for name, loader in (
            ("text", text.extract_text_from_file),
            ("html", html.extract_html),
        ):
            with self.subTest(name=name):
                path = str(self.directory / f"missing.{name}")
                result = loader(path)
                self.assertEqual(result["file"], path)
                self.assertNotIn("pages", result)
                self.assertTrue(result["error"])
                self.assertEqual(set(result["errors"]), {name})
                self.assertIn(Path(path).name, result["errors"][name])

    def test_text_metadata_has_nullable_document_fields_not_filesystem_dates(
        self,
    ) -> None:
        path = self.directory / "notes.txt"
        path.write_text("First line\nSecond line", encoding="utf-8")

        result = text.extract_text_from_file(str(path))

        metadata = result["metadata"]
        self.assert_metadata_shape(metadata)
        self.assertEqual(metadata["format"], "TXT")
        self.assertEqual(metadata["title"], "notes.txt")
        for field in set(metadata) - {"format", "title"}:
            self.assertIsNone(metadata[field])
        self.assertEqual(result["pages"][0]["text"], "First line\nSecond line")

    def test_html_reads_metadata_before_removing_tags(self) -> None:
        path = self.directory / "report.html"
        path.write_text(
            """<html><head><title>Annual &amp; quarterly report</title>
            <meta name="AUTHOR" content="Jane Doe">
            <meta name="description" content="Financials">
            <meta name="keywords" content="finance, Q4">
            <meta name="generator" content="Report builder">
            <style>body { color: red; }</style>
            <script>alert("not content");</script></head>
            <body><p>Revenue increased.</p></body></html>""",
            encoding="utf-8",
        )

        result = html.extract_html(str(path))

        metadata = result["metadata"]
        self.assert_metadata_shape(metadata)
        self.assertEqual(metadata["format"], "HTML")
        self.assertEqual(metadata["title"], "Annual & quarterly report")
        self.assertEqual(metadata["author"], "Jane Doe")
        self.assertEqual(metadata["subject"], "Financials")
        self.assertEqual(metadata["keywords"], "finance, Q4")
        self.assertEqual(metadata["creator"], "Report builder")
        self.assertIsNone(metadata["creationDate"])
        self.assertEqual(
            result["pages"][0]["text"],
            "Annual & quarterly report\nRevenue increased.",
        )

    def test_html_missing_metadata_stays_null(self) -> None:
        path = self.directory / "minimal.html"
        path.write_text('<meta name="author"><p>Body</p>', encoding="utf-8")

        metadata = html.extract_html(str(path))["metadata"]

        self.assert_metadata_shape(metadata)
        for field in set(metadata) - {"format"}:
            self.assertIsNone(metadata[field])

    def test_office_metadata_is_consistent_for_empty_and_populated_documents(
        self,
    ) -> None:
        element = SimpleNamespace(
            text="Office text",
            metadata=SimpleNamespace(page_number=1),
        )
        for elements in ([], [element]):
            with self.subTest(elements=elements):
                with patch.object(office, "partition", return_value=elements):
                    result = office.extract_text_from_office_file(
                        str(self.directory / "report.docx")
                    )

                metadata = result["metadata"]
                self.assertEqual(result["total_pages"], len(elements))
                if elements:
                    self.assertEqual(result["pages"][0]["word_count"], 2)
                self.assert_metadata_shape(metadata)
                self.assertEqual(metadata["format"], "DOCX")
                self.assertEqual(metadata["title"], "report.docx")
                self.assertIsNone(metadata["author"])
                self.assertIsNone(metadata["modDate"])

    def test_office_prefers_structured_table_over_flattened_text(self) -> None:
        table = SimpleNamespace(
            text="Name Value Alice 10",
            metadata=SimpleNamespace(
                page_number=2,
                text_as_html="<table><tr><th>Name</th><th>Value</th></tr>"
                "<tr><td>Alice</td><td>10</td></tr></table>",
            ),
        )
        with patch.object(office, "partition", return_value=[table]):
            page = office.extract_text_from_office_file("report.docx")["pages"][0]
        self.assertEqual(page["page_num"], 2)
        self.assertEqual(page["text"], "| Name | Value |\n|---|---|\n| Alice | 10 |")

    def test_office_combines_elements_by_page_before_chunking(self) -> None:
        elements = [
            SimpleNamespace(text="Repeat", metadata=SimpleNamespace(page_number=num))
            for num in (1, 1, 2)
        ]
        with patch.object(office, "partition", return_value=elements):
            result = office.extract_text_from_office_file("report.docx")
        self.assertEqual(result["total_pages"], 2)
        self.assertEqual(
            [(p["page_num"], p["text"]) for p in result["pages"]],
            [(1, "Repeat\n\nRepeat"), (2, "Repeat")],
        )

    def test_normalization_handles_native_keys_without_leaking_extra_fields(
        self,
    ) -> None:
        metadata = schemas.normalize_metadata(
            {
                "Title": "Report",
                "CreationDate": "D:20261117120000Z",
                "Trapped": False,
                "CustomField": ["not part of the schema"],
            },
            format="PDF",
        )
        self.assert_metadata_shape(metadata)
        self.assertEqual(metadata["title"], "Report")
        self.assertEqual(metadata["creationDate"], "D:20261117120000Z")
        self.assertEqual(metadata["trapped"], "False")
        self.assertIsNone(metadata["author"])
        with self.assertRaisesRegex(TypeError, "title"):
            schemas.normalize_metadata({"Title": ["invalid"]})


if __name__ == "__main__":
    unittest.main()
