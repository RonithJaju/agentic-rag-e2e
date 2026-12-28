"""Local hybrid embedding inference shared by indexing and retrieval."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from qdrant_client import models

DENSE_MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
SPARSE_MODEL_NAME = "Qdrant/bm25"
DENSE_DIMENSION = 1024
DEFAULT_DENSE_BATCH_SIZE = 8
QUERY_PROMPT_NAME = "query"


class DenseEncoder(Protocol):
    """Minimal interface satisfied by SentenceTransformer."""

    def encode(
        self,
        sentences: list[str],
        **kwargs: Any,
    ) -> Any: ...


class SparseEncoder(Protocol):
    """Minimal interface satisfied by FastEmbed SparseTextEmbedding."""

    def embed(self, documents: list[str], batch_size: int = ...) -> Iterable[Any]: ...

    def query_embed(self, query: str) -> Iterable[Any]: ...


@dataclass(frozen=True)
class HybridVector:
    """Paired dense and sparse representations for a single text input."""

    dense: list[float]
    sparse: models.SparseVector


def _to_float_list(raw: Any, label: str) -> list[float]:
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{label} must be a sequence of floats")  # noqa: TRY004
    result: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{label} contains a non-numeric value: {type(item).__name__}")  # noqa: TRY004
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"{label} contains a non-finite value")
        result.append(val)
    return result


def _to_int_list(raw: Any, label: str) -> list[int]:
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"{label} must be a sequence of integers")  # noqa: TRY004
    result: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            raise ValueError(f"{label} contains a boolean value")  # noqa: TRY004
        if hasattr(item, "item") and callable(item.item):
            item = item.item()
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{label} contains a non-integer value: {type(item).__name__}")  # noqa: TRY004
        result.append(int(item))
    return result


def validate_dense_vector(
    vector: Any,
    *,
    expected_dimension: int = DENSE_DIMENSION,
    label: str = "dense vector",
) -> list[float]:
    """Convert and validate a dense embedding vector."""
    values = _to_float_list(vector, label)
    if len(values) != expected_dimension:
        raise ValueError(
            f"{label} dimension mismatch: expected {expected_dimension}, got {len(values)}"
        )
    norm_sq = sum(v * v for v in values)
    if not math.isfinite(norm_sq) or norm_sq == 0.0:
        raise ValueError(f"{label} must have a finite, nonzero norm")
    return values


def validate_sparse_vector(
    raw: Any,
    *,
    label: str = "sparse vector",
) -> models.SparseVector:
    """Convert and validate a FastEmbed SparseEmbedding or Qdrant SparseVector."""
    from qdrant_client import models

    if isinstance(raw, models.SparseVector) or (
        hasattr(raw, "indices") and hasattr(raw, "values")
    ):
        indices = _to_int_list(raw.indices, f"{label} indices")
        values = _to_float_list(raw.values, f"{label} values")
    else:
        raise ValueError(f"{label} must provide 'indices' and 'values' attributes")

    if len(indices) != len(values):
        raise ValueError(
            f"{label} indices/values length mismatch: "
            f"{len(indices)} indices vs {len(values)} values"
        )
    return models.SparseVector(indices=indices, values=values)


class HybridEmbedder:
    """Generate paired dense (Qwen3) and sparse (BM25) embeddings locally.

    Models are loaded once per embedder instance and reused across calls.
    Default execution is CPU-compatible; CUDA is not required.
    """

    def __init__(
        self,
        *,
        dense_model_name: str = DENSE_MODEL_NAME,
        sparse_model_name: str = SPARSE_MODEL_NAME,
        dense_dimension: int = DENSE_DIMENSION,
        dense_batch_size: int = DEFAULT_DENSE_BATCH_SIZE,
        show_progress_bar: bool = False,
        dense_encoder: DenseEncoder | None = None,
        sparse_encoder: SparseEncoder | None = None,
    ) -> None:
        if dense_dimension <= 0:
            raise ValueError("dense_dimension must be positive")
        if dense_batch_size <= 0:
            raise ValueError("dense_batch_size must be positive")

        self.dense_model_name = dense_model_name
        self.sparse_model_name = sparse_model_name
        self.dense_dimension = dense_dimension
        self.dense_batch_size = dense_batch_size
        self.show_progress_bar = show_progress_bar

        self._dense_encoder = dense_encoder
        self._sparse_encoder = sparse_encoder

    def _get_dense_encoder(self) -> DenseEncoder:
        encoder = self._dense_encoder
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            loaded: Any = SentenceTransformer(self.dense_model_name)
            self._dense_encoder = loaded
            return loaded
        return encoder

    def _get_sparse_encoder(self) -> SparseEncoder:
        encoder = self._sparse_encoder
        if encoder is None:
            from fastembed import SparseTextEmbedding

            encoder = SparseTextEmbedding(model_name=self.sparse_model_name)
            self._sparse_encoder = encoder
        return encoder

    def embed_documents(self, texts: Sequence[str] | Iterable[str]) -> list[HybridVector]:
        """Embed a batch of document texts without a query instruction.

        Returns one HybridVector per input text, in input order.
        """
        batch = list(texts)
        if not batch:
            return []

        for index, text in enumerate(batch):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Document text at index {index} must be a nonblank string")

        dense_encoder = self._get_dense_encoder()
        sparse_encoder = self._get_sparse_encoder()

        raw_dense = dense_encoder.encode(
            batch,
            batch_size=self.dense_batch_size,
            normalize_embeddings=True,
            show_progress_bar=self.show_progress_bar,
        )
        dense_rows = list(raw_dense)
        if len(dense_rows) != len(batch):
            raise ValueError(
                f"Dense encoder returned {len(dense_rows)} vectors for {len(batch)} documents"
            )

        sparse_rows = list(sparse_encoder.embed(batch))
        if len(sparse_rows) != len(batch):
            raise ValueError(
                f"Sparse encoder returned {len(sparse_rows)} vectors for {len(batch)} documents"
            )

        vectors: list[HybridVector] = []
        for index, (d_raw, s_raw) in enumerate(zip(dense_rows, sparse_rows, strict=True)):
            dense = validate_dense_vector(
                d_raw,
                expected_dimension=self.dense_dimension,
                label=f"document[{index}] dense vector",
            )
            sparse = validate_sparse_vector(
                s_raw,
                label=f"document[{index}] sparse vector",
            )
            vectors.append(HybridVector(dense=dense, sparse=sparse))

        return vectors

    def embed_query(self, text: str) -> HybridVector:
        """Embed a single search query using the Qwen query prompt and BM25 query_embed."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Query text must be a nonblank string")

        dense_encoder = self._get_dense_encoder()
        sparse_encoder = self._get_sparse_encoder()

        raw_dense = dense_encoder.encode(
            [text],
            normalize_embeddings=True,
            prompt_name=QUERY_PROMPT_NAME,
            show_progress_bar=False,
        )
        dense_rows = list(raw_dense)
        if len(dense_rows) != 1:
            raise ValueError(
                f"Dense encoder returned {len(dense_rows)} vectors for 1 query"
            )
        dense = validate_dense_vector(
            dense_rows[0],
            expected_dimension=self.dense_dimension,
            label="query dense vector",
        )

        sparse_rows = list(sparse_encoder.query_embed(text))
        if len(sparse_rows) != 1:
            raise ValueError(
                f"Sparse encoder returned {len(sparse_rows)} vectors for 1 query"
            )
        sparse = validate_sparse_vector(
            sparse_rows[0],
            label="query sparse vector",
        )

        return HybridVector(dense=dense, sparse=sparse)
