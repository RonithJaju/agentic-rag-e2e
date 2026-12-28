"""Tests for Qdrant hybrid indexing, native RRF retrieval, and CLIs."""

from __future__ import annotations

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from agentic_rag_e2e.embeddings import DENSE_DIMENSION
from agentic_rag_e2e.indexing import (
    IndexingError,
    index_chunks,
    index_directory,
    load_chunks_from_file,
)
from agentic_rag_e2e.indexing import (
    main as index_main,
)
from agentic_rag_e2e.ingestion.chunking.chonk import Chunk
from agentic_rag_e2e.qdrant_store import (
    DEFAULT_COLLECTION,
    CollectionSchemaError,
    ensure_collection,
    load_qdrant_settings,
    upsert_points,
)
from agentic_rag_e2e.retrieval import main as search_main
from agentic_rag_e2e.retrieval import search


def _make_dense(weights: dict[int, float]) -> list[float]:
    vec = [0.0] * DENSE_DIMENSION
    for idx, val in weights.items():
        vec[idx] = val
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        raise ValueError("vector must be nonzero")
    return [v / norm for v in vec]


def _make_chunk(
    name: str,
    content: str,
    *,
    source: str = "doc_a.txt",
    page_num: int = 1,
    section_path: list[str] | None = None,
    start_index: int = 0,
    end_index: int | None = None,
    extra_metadata: dict | None = None,
) -> Chunk:
    end = start_index + len(content) if end_index is None else end_index
    meta = {
        "source": source,
        "page_num": page_num,
        "section_path": section_path if section_path is not None else ["Intro"],
        "block_types": ["paragraph"],
        **(extra_metadata or {}),
    }
    return Chunk(
        content=content,
        metadata=meta,
        chunk_id=str(uuid5(NAMESPACE_URL, f"{source}|{page_num}|{name}")),
        start_index=start_index,
        end_index=end,
    )


class MappingEmbedder:
    """Deterministic fake embedder backed by lookup tables."""

    def __init__(
        self,
        doc_vectors: dict[str, tuple[list[float], models.SparseVector]],
        query_vectors: dict[str, tuple[list[float], models.SparseVector]],
    ) -> None:
        self.doc_vectors = doc_vectors
        self.query_vectors = query_vectors
        self.dense_dimension = DENSE_DIMENSION
        self.doc_calls = 0

    def embed_documents(self, texts: list[str]) -> list[SimpleNamespace]:
        self.doc_calls += 1
        return [
            SimpleNamespace(dense=self.doc_vectors[t][0], sparse=self.doc_vectors[t][1])
            for t in texts
        ]

    def embed_query(self, text: str) -> SimpleNamespace:
        dense, sparse = self.query_vectors[text]
        return SimpleNamespace(dense=dense, sparse=sparse)


class TestQdrantSettingsAndRetries(unittest.TestCase):
    def test_settings_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "QDRANT_URL"):
            load_qdrant_settings({"QDRANT_API_KEY": "secret"})

        with self.assertRaisesRegex(ValueError, "QDRANT_API_KEY"):
            load_qdrant_settings({"QDRANT_URL": "https://example.cloud.qdrant.io"})

        with self.assertRaisesRegex(ValueError, "HTTPS"):
            load_qdrant_settings(
                {
                    "QDRANT_URL": "http://example.cloud.qdrant.io",
                    "QDRANT_API_KEY": "secret",
                }
            )

        settings = load_qdrant_settings(
            {
                "QDRANT_URL": "https://example.cloud.qdrant.io",
                "QDRANT_API_KEY": "secret",
            }
        )
        self.assertEqual(settings.collection_name, DEFAULT_COLLECTION)
        self.assertGreater(settings.timeout_s, 0)

    def test_upsert_retries_transient_errors_only(self) -> None:
        class HttpError(Exception):
            def __init__(self, status_code: int) -> None:
                super().__init__(f"HTTP {status_code}")
                self.status_code = status_code

        point = models.PointStruct(
            id=str(uuid5(NAMESPACE_URL, "retry-test")),
            vector={
                "dense": _make_dense({0: 1.0}),
                "sparse": models.SparseVector(indices=[1], values=[1.0]),
            },
            payload={"content": "hello", "metadata": {}, "start_index": 0, "end_index": 5},
        )

        # Succeeds on 3rd attempt after 429 and 503.
        calls = 0
        sleeps: list[float] = []

        class FlakyClient:
            def upsert(self, **kwargs) -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise HttpError(429)
                if calls == 2:
                    raise HttpError(503)

        count = upsert_points(
            FlakyClient(),  # type: ignore[arg-type]
            DEFAULT_COLLECTION,
            [point],
            sleep_fn=sleeps.append,
        )
        self.assertEqual(count, 1)
        self.assertEqual(calls, 3)
        self.assertEqual(len(sleeps), 2)

        # Does not retry 401 auth error.
        auth_calls = 0

        class AuthFailClient:
            def upsert(self, **kwargs) -> None:
                nonlocal auth_calls
                auth_calls += 1
                raise HttpError(401)

        with self.assertRaises(HttpError):
            upsert_points(
                AuthFailClient(),  # type: ignore[arg-type]
                DEFAULT_COLLECTION,
                [point],
                sleep_fn=sleeps.append,
            )
        self.assertEqual(auth_calls, 1)


class TestHybridIndexingAndRetrieval(unittest.TestCase):
    def setUp(self) -> None:
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.export_dir = Path(self.temp_dir.name)

    def test_multi_batch_export_indexing_is_idempotent_and_preserves_payload(self) -> None:
        chunks = [
            _make_chunk(
                f"c{i}",
                f"Synthetic chunk {i} about table metrics",
                source="metrics.pdf",
                page_num=i + 1,
                section_path=["Results", f"Part {i}"],
                start_index=100 + i * 10,
                end_index=150 + i * 10,
                extra_metadata={
                    "source_spans": [
                        {"start": 0, "end": 20},
                        {"start": 100 + i * 10, "end": 150 + i * 10},
                    ],
                    "has_table": True,
                },
            )
            for i in range(5)
        ]
        export_file = self.export_dir / "metrics.pdf.chunks.json"
        export_file.write_text(
            json.dumps([c.to_dict() for c in chunks]),
            encoding="utf-8",
        )
        # Include an empty valid document export to ensure it is distinguished from errors.
        (self.export_dir / "empty.txt.chunks.json").write_text("[]", encoding="utf-8")

        doc_vectors = {
            c.content: (
                _make_dense({i: 1.0}),
                models.SparseVector(indices=[i + 1], values=[1.0 + i * 0.1]),
            )
            for i, c in enumerate(chunks)
        }
        embedder = MappingEmbedder(doc_vectors, {})

        report1 = index_directory(
            self.export_dir,
            embedder=embedder,  # type: ignore[arg-type]
            client=self.client,
            collection_name=DEFAULT_COLLECTION,
            batch_size=2,
        )
        self.assertTrue(report1.collection_created)
        self.assertEqual(report1.documents_processed, 2)
        self.assertEqual(report1.empty_documents, 1)
        self.assertEqual(report1.chunks_acknowledged, 5)
        self.assertEqual(self.client.count(DEFAULT_COLLECTION, exact=True).count, 5)

        # Repeat upload: count must not grow.
        report2 = index_directory(
            self.export_dir,
            embedder=embedder,  # type: ignore[arg-type]
            client=self.client,
            collection_name=DEFAULT_COLLECTION,
            batch_size=2,
        )
        self.assertFalse(report2.collection_created)
        self.assertEqual(report2.chunks_acknowledged, 5)
        self.assertEqual(self.client.count(DEFAULT_COLLECTION, exact=True).count, 5)

        # Verify round-trip of UUID, both vectors, content, nested metadata, and offsets.
        target = chunks[2]
        points = self.client.retrieve(
            collection_name=DEFAULT_COLLECTION,
            ids=[target.chunk_id],
            with_payload=True,
            with_vectors=True,
        )
        self.assertEqual(len(points), 1)
        pt = points[0]
        self.assertEqual(str(pt.id), target.chunk_id)
        self.assertNotIn("chunk_id", pt.payload)
        self.assertEqual(pt.payload["content"], target.content)
        self.assertEqual(pt.payload["metadata"], target.metadata)
        self.assertEqual(pt.payload["start_index"], target.start_index)
        self.assertEqual(pt.payload["end_index"], target.end_index)
        self.assertIn("dense", pt.vector)
        self.assertIn("sparse", pt.vector)
        self.assertEqual(len(pt.vector["dense"]), DENSE_DIMENSION)
        self.assertEqual(pt.vector["sparse"].indices, [3])

    def test_native_rrf_promotes_joint_match_and_applies_source_filter(self) -> None:
        # Three distinct chunks with non-tied dense and sparse scores:
        # - both_match: rank 2 in dense, rank 2 in sparse -> promoted to #1 by RRF
        # - dense_only: rank 1 in dense, absent in sparse (from other.txt)
        # - sparse_only: rank 1 in sparse, weak in dense
        both = _make_chunk(
            "both",
            "Retention policy applies to archived backups.",
            source="policy.txt",
            section_path=["Security", "Retention"],
        )
        dense_top = _make_chunk(
            "dense_top",
            "Data lifecycle and storage duration guidelines.",
            source="other.txt",
            section_path=["Storage"],
        )
        sparse_top = _make_chunk(
            "sparse_top",
            "Retention retention retention policy reference.",
            source="policy.txt",
            section_path=["Appendix"],
        )
        fillers = [
            _make_chunk(
                f"filler_{i}",
                f"Unrelated document {i} about coffee brewing.",
                source="other.txt",
                section_path=["Misc"],
            )
            for i in range(4)
        ]

        doc_vectors = {
            dense_top.content: (
                _make_dense({0: 0.99, 1: 0.14}),
                models.SparseVector(indices=[99], values=[0.2]),
            ),
            both.content: (
                _make_dense({0: 0.85, 1: 0.52}),
                models.SparseVector(indices=[10], values=[2.0]),
            ),
            sparse_top.content: (
                _make_dense({0: -0.9, 1: 0.43}),
                models.SparseVector(indices=[10], values=[5.0]),
            ),
        }
        for i, f in enumerate(fillers):
            doc_vectors[f.content] = (
                _make_dense({0: 0.60 - i * 0.08, 2 + i: 0.80}),
                models.SparseVector(indices=[50 + i], values=[1.0]),
            )
        query_text = "retention policy"
        empty_lex_query = "???"
        query_vectors = {
            query_text: (
                _make_dense({0: 1.0}),
                models.SparseVector(indices=[10], values=[1.0]),
            ),
            empty_lex_query: (
                _make_dense({0: 1.0}),
                models.SparseVector(indices=[], values=[]),
            ),
        }
        embedder = MappingEmbedder(doc_vectors, query_vectors)

        index_chunks(
            [both, dense_top, sparse_top, *fillers],
            embedder=embedder,  # type: ignore[arg-type]
            client=self.client,
            collection_name=DEFAULT_COLLECTION,
            batch_size=2,
        )

        # Unfiltered hybrid RRF promotes `both` (supported by both branches) to rank 1.
        hybrid = search(
            query_text,
            client=self.client,
            embedder=embedder,  # type: ignore[arg-type]
            collection_name=DEFAULT_COLLECTION,
            top_k=3,
            candidate_limit=10,
        )
        self.assertEqual(hybrid.mode, "hybrid")
        self.assertEqual(len(hybrid.results), 3)
        self.assertEqual(hybrid.results[0].chunk_id, both.chunk_id)
        self.assertEqual(hybrid.results[0].rank, 1)
        self.assertEqual(hybrid.results[0].source, "policy.txt")
        self.assertEqual(hybrid.results[0].page_num, 1)
        self.assertEqual(hybrid.results[0].section_path, ["Security", "Retention"])

        # top_k respected.
        top1 = search(
            query_text,
            client=self.client,
            embedder=embedder,  # type: ignore[arg-type]
            collection_name=DEFAULT_COLLECTION,
            top_k=1,
            candidate_limit=10,
        )
        self.assertEqual(len(top1.results), 1)

        # Source filter excludes dense_top from other.txt.
        filtered = search(
            query_text,
            client=self.client,
            embedder=embedder,  # type: ignore[arg-type]
            collection_name=DEFAULT_COLLECTION,
            top_k=10,
            candidate_limit=10,
            source="policy.txt",
        )
        self.assertTrue(all(r.source == "policy.txt" for r in filtered.results))
        self.assertNotIn(dense_top.chunk_id, {r.chunk_id for r in filtered.results})

        # Empty lexical query falls back to dense-only and still applies source filter.
        dense_only = search(
            empty_lex_query,
            client=self.client,
            embedder=embedder,  # type: ignore[arg-type]
            collection_name=DEFAULT_COLLECTION,
            top_k=5,
            candidate_limit=10,
            source="policy.txt",
        )
        self.assertEqual(dense_only.mode, "dense")
        self.assertTrue(all(r.source == "policy.txt" for r in dense_only.results))
        self.assertEqual(dense_only.results[0].chunk_id, both.chunk_id)

    def test_mismatched_collection_is_not_overwritten(self) -> None:
        self.client.create_collection(
            collection_name="wrong_schema",
            vectors_config={"dense": models.VectorParams(size=4, distance=models.Distance.DOT)},
        )
        with self.assertRaisesRegex(CollectionSchemaError, "expected 1024"):
            ensure_collection(self.client, "wrong_schema")
        # Confirm original schema stayed intact.
        info = self.client.get_collection("wrong_schema")
        self.assertEqual(info.config.params.vectors["dense"].size, 4)

    def test_search_does_not_create_missing_collection(self) -> None:
        embedder = MappingEmbedder({}, {})
        with self.assertRaisesRegex(LookupError, "does not exist"):
            search(
                "anything",
                client=self.client,
                embedder=embedder,  # type: ignore[arg-type]
                collection_name="missing_col",
            )
        self.assertFalse(self.client.collection_exists("missing_col"))

    def test_legacy_24_char_hash_id_fails_clearly(self) -> None:
        bad_file = self.export_dir / "legacy.txt.chunks.json"
        bad_file.write_text(
            json.dumps(
                [
                    {
                        "chunk_id": "a1b2c3d4e5f60718293a4b5c",
                        "content": "legacy text",
                        "metadata": {"source": "legacy.txt"},
                        "start_index": 0,
                        "end_index": 11,
                    }
                ]
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "legacy 24-character hash"):
            load_chunks_from_file(bad_file)

    def test_failed_upload_raises_and_exits_nonzero(self) -> None:
        c = _make_chunk("fail1", "will fail upload")
        export_file = self.export_dir / "fail.txt.chunks.json"
        export_file.write_text(json.dumps([c.to_dict()]), encoding="utf-8")
        embedder = MappingEmbedder(
            {
                c.content: (
                    _make_dense({0: 1.0}),
                    models.SparseVector(indices=[1], values=[1.0]),
                )
            },
            {},
        )

        # Fail directly in index_chunks.
        with (
            patch.object(self.client, "upsert", side_effect=RuntimeError("boom")),
            self.assertRaises(IndexingError),
        ):
            index_chunks(
                [c],
                embedder=embedder,  # type: ignore[arg-type]
                client=self.client,
                collection_name=DEFAULT_COLLECTION,
            )

        # CLI exits nonzero on failure.
        settings = load_qdrant_settings(
            {
                "QDRANT_URL": "https://example.cloud.qdrant.io",
                "QDRANT_API_KEY": "secret",
            }
        )
        with (
            patch("agentic_rag_e2e.indexing.load_qdrant_settings", return_value=settings),
            patch("agentic_rag_e2e.indexing.create_qdrant_client", return_value=self.client),
            patch("agentic_rag_e2e.indexing.HybridEmbedder", return_value=embedder),
            patch.object(self.client, "upsert", side_effect=RuntimeError("boom")),
            patch.object(self.client, "close"),
            redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as ctx:
                index_main([str(self.export_dir)])
            self.assertNotEqual(ctx.exception.code, 0)

    def test_search_cli_json_stdout_is_clean(self) -> None:
        c = _make_chunk("j1", "Retention policy details.", source="policy.txt")
        embedder = MappingEmbedder(
            {
                c.content: (
                    _make_dense({0: 1.0}),
                    models.SparseVector(indices=[7], values=[1.5]),
                )
            },
            {
                "retention": (
                    _make_dense({0: 1.0}),
                    models.SparseVector(indices=[7], values=[1.0]),
                )
            },
        )
        index_chunks(
            [c],
            embedder=embedder,  # type: ignore[arg-type]
            client=self.client,
            collection_name=DEFAULT_COLLECTION,
        )

        settings = load_qdrant_settings(
            {
                "QDRANT_URL": "https://example.cloud.qdrant.io",
                "QDRANT_API_KEY": "secret",
            }
        )
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        with (
            patch("agentic_rag_e2e.retrieval.load_qdrant_settings", return_value=settings),
            patch("agentic_rag_e2e.retrieval.create_qdrant_client", return_value=self.client),
            patch("agentic_rag_e2e.retrieval.HybridEmbedder", return_value=embedder),
            patch.object(self.client, "close"),
            redirect_stdout(stdout_buf),
            redirect_stderr(stderr_buf),
        ):
            search_main(["retention", "--top-k", "5", "--json"])

        parsed = json.loads(stdout_buf.getvalue())
        self.assertEqual(parsed["mode"], "hybrid")
        self.assertEqual(len(parsed["results"]), 1)
        self.assertEqual(parsed["results"][0]["chunk_id"], c.chunk_id)
        self.assertEqual(parsed["results"][0]["content"], c.content)
        self.assertEqual(parsed["results"][0]["metadata"], c.metadata)


if __name__ == "__main__":
    unittest.main()
