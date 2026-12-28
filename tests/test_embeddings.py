"""Unit tests for local hybrid embedding wrapper using lightweight fake encoders."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from typing import Any

from agentic_rag_e2e.embeddings import (
    DENSE_DIMENSION,
    QUERY_PROMPT_NAME,
    HybridEmbedder,
)


def _unit_vector(dim: int = DENSE_DIMENSION, hot_index: int = 0) -> list[float]:
    vec = [0.0] * dim
    vec[hot_index] = 1.0
    return vec


class FakeDenseEncoder:
    def __init__(
        self,
        outputs: list[list[float]] | None = None,
        *,
        dim: int = DENSE_DIMENSION,
    ) -> None:
        self.outputs = outputs
        self.dim = dim
        self.calls: list[dict[str, Any]] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 8,
        normalize_embeddings: bool = True,
        prompt_name: str | None = None,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        self.calls.append(
            {
                "sentences": list(sentences),
                "batch_size": batch_size,
                "normalize_embeddings": normalize_embeddings,
                "prompt_name": prompt_name,
                "show_progress_bar": show_progress_bar,
            }
        )
        if self.outputs is not None:
            return self.outputs
        return [_unit_vector(self.dim, i % self.dim) for i in range(len(sentences))]


class FakeSparseEncoder:
    def __init__(
        self,
        doc_outputs: list[Any] | None = None,
        query_outputs: list[Any] | None = None,
    ) -> None:
        self.doc_outputs = doc_outputs
        self.query_outputs = query_outputs
        self.embed_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def embed(self, documents: list[str], batch_size: int = 256) -> list[Any]:
        del batch_size
        self.embed_calls.append(list(documents))
        if self.doc_outputs is not None:
            return self.doc_outputs
        return [
            SimpleNamespace(indices=[i + 1], values=[float(i + 1) * 0.5])
            for i in range(len(documents))
        ]

    def query_embed(self, query: str) -> list[Any]:
        self.query_calls.append(query)
        if self.query_outputs is not None:
            return self.query_outputs
        return [SimpleNamespace(indices=[42], values=[1.25])]


class TestHybridEmbedder(unittest.TestCase):
    def test_document_embedding_uses_no_query_prompt_and_preserves_order(self) -> None:
        dense = FakeDenseEncoder()
        sparse = FakeSparseEncoder()
        embedder = HybridEmbedder(
            dense_batch_size=8,
            show_progress_bar=False,
            dense_encoder=dense,
            sparse_encoder=sparse,
        )

        docs = ["alpha doc", "beta doc", "gamma doc"]
        vectors = embedder.embed_documents(docs)

        self.assertEqual(len(vectors), 3)
        self.assertEqual(len(dense.calls), 1)
        self.assertIsNone(dense.calls[0]["prompt_name"])
        self.assertTrue(dense.calls[0]["normalize_embeddings"])
        self.assertEqual(dense.calls[0]["batch_size"], 8)
        self.assertFalse(dense.calls[0]["show_progress_bar"])
        self.assertEqual(sparse.embed_calls, [docs])
        self.assertEqual(sparse.query_calls, [])

        # Confirm ordering matches input order.
        for idx, vec in enumerate(vectors):
            self.assertEqual(vec.dense[idx], 1.0)
            self.assertEqual(vec.sparse.indices, [idx + 1])
            self.assertEqual(vec.sparse.values, [(idx + 1) * 0.5])
            self.assertIsInstance(vec.dense, list)
            self.assertIsInstance(vec.sparse.indices, list)
            self.assertIsInstance(vec.sparse.values, list)

    def test_query_embedding_uses_query_prompt_and_bm25_query_embed(self) -> None:
        dense = FakeDenseEncoder()
        sparse = FakeSparseEncoder()
        embedder = HybridEmbedder(dense_encoder=dense, sparse_encoder=sparse)

        result = embedder.embed_query("retention policy")

        self.assertEqual(len(dense.calls), 1)
        self.assertEqual(dense.calls[0]["prompt_name"], QUERY_PROMPT_NAME)
        self.assertTrue(dense.calls[0]["normalize_embeddings"])
        self.assertEqual(dense.calls[0]["sentences"], ["retention policy"])
        self.assertEqual(sparse.embed_calls, [])
        self.assertEqual(sparse.query_calls, ["retention policy"])
        self.assertEqual(result.sparse.indices, [42])
        self.assertEqual(result.sparse.values, [1.25])

    def test_empty_lexical_query_returns_empty_sparse_vector(self) -> None:
        dense = FakeDenseEncoder()
        sparse = FakeSparseEncoder(
            query_outputs=[SimpleNamespace(indices=[], values=[])]
        )
        embedder = HybridEmbedder(dense_encoder=dense, sparse_encoder=sparse)

        result = embedder.embed_query("???")

        self.assertEqual(len(result.dense), DENSE_DIMENSION)
        self.assertEqual(result.sparse.indices, [])
        self.assertEqual(result.sparse.values, [])

    def test_blank_query_and_blank_document_rejected(self) -> None:
        embedder = HybridEmbedder(
            dense_encoder=FakeDenseEncoder(),
            sparse_encoder=FakeSparseEncoder(),
        )
        for bad in ("", "   ", "\n\t"):
            with self.subTest(query=bad), self.assertRaises(ValueError):
                embedder.embed_query(bad)
            with self.subTest(doc=bad), self.assertRaises(ValueError):
                embedder.embed_documents([bad])

    def test_empty_document_batch_returns_empty_list(self) -> None:
        dense = FakeDenseEncoder()
        sparse = FakeSparseEncoder()
        embedder = HybridEmbedder(dense_encoder=dense, sparse_encoder=sparse)

        self.assertEqual(embedder.embed_documents([]), [])
        self.assertEqual(dense.calls, [])
        self.assertEqual(sparse.embed_calls, [])

    def test_count_mismatches_raise_value_error(self) -> None:
        embedder_bad_dense = HybridEmbedder(
            dense_encoder=FakeDenseEncoder(outputs=[_unit_vector()]),
            sparse_encoder=FakeSparseEncoder(),
        )
        with self.assertRaisesRegex(ValueError, "Dense encoder returned 1"):
            embedder_bad_dense.embed_documents(["one", "two"])

        embedder_bad_sparse = HybridEmbedder(
            dense_encoder=FakeDenseEncoder(),
            sparse_encoder=FakeSparseEncoder(
                doc_outputs=[SimpleNamespace(indices=[1], values=[1.0])]
            ),
        )
        with self.assertRaisesRegex(ValueError, "Sparse encoder returned 1"):
            embedder_bad_sparse.embed_documents(["one", "two"])

    def test_invalid_dense_vectors_rejected(self) -> None:
        sparse = FakeSparseEncoder()

        # Wrong dimension
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            HybridEmbedder(
                dense_encoder=FakeDenseEncoder(dim=4),
                sparse_encoder=sparse,
            ).embed_query("test")

        # Zero norm
        with self.assertRaisesRegex(ValueError, "nonzero norm"):
            HybridEmbedder(
                dense_encoder=FakeDenseEncoder(outputs=[[0.0] * DENSE_DIMENSION]),
                sparse_encoder=sparse,
            ).embed_query("test")

        # NaN
        nan_vec = _unit_vector()
        nan_vec[5] = math.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            HybridEmbedder(
                dense_encoder=FakeDenseEncoder(outputs=[nan_vec]),
                sparse_encoder=sparse,
            ).embed_query("test")

        # Inf
        inf_vec = _unit_vector()
        inf_vec[5] = math.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            HybridEmbedder(
                dense_encoder=FakeDenseEncoder(outputs=[inf_vec]),
                sparse_encoder=sparse,
            ).embed_query("test")

    def test_invalid_sparse_vectors_rejected(self) -> None:
        dense = FakeDenseEncoder()

        # Mismatched lengths
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            HybridEmbedder(
                dense_encoder=dense,
                sparse_encoder=FakeSparseEncoder(
                    query_outputs=[SimpleNamespace(indices=[1, 2], values=[1.0])]
                ),
            ).embed_query("test")

        # Non-finite weight
        with self.assertRaisesRegex(ValueError, "non-finite"):
            HybridEmbedder(
                dense_encoder=dense,
                sparse_encoder=FakeSparseEncoder(
                    query_outputs=[SimpleNamespace(indices=[1], values=[math.nan])]
                ),
            ).embed_query("test")

        # Boolean index
        with self.assertRaisesRegex(ValueError, "boolean"):
            HybridEmbedder(
                dense_encoder=dense,
                sparse_encoder=FakeSparseEncoder(
                    query_outputs=[SimpleNamespace(indices=[True], values=[1.0])]
                ),
            ).embed_query("test")


if __name__ == "__main__":
    unittest.main()
