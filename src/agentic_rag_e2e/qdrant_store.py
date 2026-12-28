"""Qdrant connection, collection schema validation, and batch persistence."""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from agentic_rag_e2e.embeddings import DENSE_DIMENSION
from agentic_rag_e2e.ingestion.chunking.chonk import Chunk

if TYPE_CHECKING:
    from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

DEFAULT_COLLECTION = "document_chunks_v1"
DEFAULT_TIMEOUT_S = 30
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
SOURCE_METADATA_FIELD = "metadata.source"

TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_UPSERT_ATTEMPTS = 3
DEFAULT_BACKOFF_BASE_S = 0.5
DEFAULT_BACKOFF_CAP_S = 8.0


class CollectionSchemaError(ValueError):
    """Raised when an existing Qdrant collection does not match the required schema."""


@dataclass(frozen=True)
class QdrantSettings:
    """Connection settings loaded from environment variables."""

    url: str
    api_key: str
    collection_name: str = DEFAULT_COLLECTION
    timeout_s: int = DEFAULT_TIMEOUT_S


def load_qdrant_settings(
    environ: Mapping[str, str] | None = None,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> QdrantSettings:
    """Load and validate Qdrant Cloud settings from environment variables."""
    env = os.environ if environ is None else environ
    url = (env.get("QDRANT_URL") or "").strip()
    api_key = (env.get("QDRANT_API_KEY") or "").strip()
    collection_name = (env.get("QDRANT_COLLECTION") or DEFAULT_COLLECTION).strip()

    if not url:
        raise ValueError(
            "QDRANT_URL is missing. Set QDRANT_URL to your Qdrant Cloud HTTPS endpoint."
        )
    if not api_key:
        raise ValueError(
            "QDRANT_API_KEY is missing. Set QDRANT_API_KEY using your secret manager."
        )
    if not collection_name:
        raise ValueError("QDRANT_COLLECTION must not be empty.")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be a finite positive number.")

    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(
            f"QDRANT_URL must use HTTPS for Qdrant Cloud connections (got scheme {parsed.scheme!r})."
        )

    return QdrantSettings(
        url=url,
        api_key=api_key,
        collection_name=collection_name,
        timeout_s=timeout_s,
    )


def create_qdrant_client(settings: QdrantSettings) -> QdrantClient:
    """Construct a synchronous QdrantClient with TLS verification enabled."""
    from qdrant_client import QdrantClient

    # Keep TLS verification enabled (default verify=True).
    return QdrantClient(
        url=settings.url,
        api_key=settings.api_key,
        timeout=settings.timeout_s,
        verify=True,
    )


def _format_vector_config_summary(config: Any) -> str:
    if config is None:
        return "none"
    if isinstance(config, Mapping):
        parts = [f"{name}(size={v.size}, distance={v.distance})" for name, v in config.items()]
        return "{" + ", ".join(parts) + "}"
    return f"unnamed(size={config.size}, distance={config.distance})"


def _format_sparse_config_summary(config: Any) -> str:
    if not config:
        return "none"
    parts = [f"{name}(modifier={v.modifier})" for name, v in config.items()]
    return "{" + ", ".join(parts) + "}"


def validate_collection(
    client: QdrantClient,
    collection_name: str,
    *,
    dense_dimension: int = DENSE_DIMENSION,
) -> None:
    """Validate that a collection exists and matches the hybrid dense+sparse IDF schema.

    Raises FileNotFoundError / LookupError if absent, or CollectionSchemaError on mismatch.
    Never creates, drops, or modifies the collection.
    """
    from qdrant_client import models

    if not client.collection_exists(collection_name):
        raise LookupError(
            f"Qdrant collection {collection_name!r} does not exist. "
            "Run rag-index to create and populate it before searching."
        )

    info = client.get_collection(collection_name)
    params = info.config.params
    vectors_config = params.vectors
    sparse_config = params.sparse_vectors

    mismatches: list[str] = []

    if not isinstance(vectors_config, Mapping) or DENSE_VECTOR_NAME not in vectors_config:
        mismatches.append(
            f"dense vector {DENSE_VECTOR_NAME!r}: expected named VectorParams"
            f"(size={dense_dimension}, distance={models.Distance.COSINE}), "
            f"got {_format_vector_config_summary(vectors_config)}"
        )
    else:
        dense_params = vectors_config[DENSE_VECTOR_NAME]
        if dense_params.size != dense_dimension:
            mismatches.append(
                f"dense vector size: expected {dense_dimension}, got {dense_params.size}"
            )
        if dense_params.distance != models.Distance.COSINE:
            mismatches.append(
                f"dense vector distance: expected {models.Distance.COSINE}, "
                f"got {dense_params.distance}"
            )

    if not isinstance(sparse_config, Mapping) or SPARSE_VECTOR_NAME not in sparse_config:
        mismatches.append(
            f"sparse vector {SPARSE_VECTOR_NAME!r}: expected named SparseVectorParams"
            f"(modifier={models.Modifier.IDF}), "
            f"got {_format_sparse_config_summary(sparse_config)}"
        )
    else:
        sparse_params = sparse_config[SPARSE_VECTOR_NAME]
        if sparse_params.modifier != models.Modifier.IDF:
            mismatches.append(
                f"sparse vector modifier: expected {models.Modifier.IDF}, "
                f"got {sparse_params.modifier}"
            )

    if mismatches:
        details = "; ".join(mismatches)
        raise CollectionSchemaError(
            f"Collection {collection_name!r} schema mismatch: {details}. "
            "Choose a new versioned collection name via QDRANT_COLLECTION instead of "
            "overwriting or dropping this collection."
        )


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    *,
    dense_dimension: int = DENSE_DIMENSION,
) -> bool:
    """Create the hybrid collection if absent, or validate it if it already exists.

    Returns True if the collection was created, False if it already existed.
    Never drops or recreates an existing collection.
    """
    from qdrant_client import models

    if client.collection_exists(collection_name):
        validate_collection(client, collection_name, dense_dimension=dense_dimension)
        return False

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=dense_dimension,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )

    try:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=SOURCE_METADATA_FIELD,
            field_schema=models.PayloadSchemaType.KEYWORD,
            wait=True,
        )
    except Exception:  # noqa: BLE001 - Local mode or limited keys may not support payload index provisioning.
        logger.warning(
            "Could not create payload index on %s in collection %r; continuing.",
            SOURCE_METADATA_FIELD,
            collection_name,
        )

    return True


def build_point(
    chunk: Chunk,
    dense: list[float],
    sparse: models.SparseVector,
) -> models.PointStruct:
    """Build a Qdrant PointStruct from a Chunk and its paired hybrid vectors."""
    from qdrant_client import models

    payload = chunk.to_dict()
    payload.pop("chunk_id", None)

    return models.PointStruct(
        id=chunk.chunk_id,
        vector={
            DENSE_VECTOR_NAME: dense,
            SPARSE_VECTOR_NAME: sparse,
        },
        payload=payload,
    )


def _extract_status_code(exc: BaseException) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    resp_status = getattr(response, "status_code", None)
    if isinstance(resp_status, int):
        return resp_status
    return None


def _is_retryable_error(exc: BaseException) -> bool:
    if isinstance(exc, (CollectionSchemaError, ValueError, TypeError)):
        return False

    status = _extract_status_code(exc)
    if status is not None:
        return status in TRANSIENT_STATUS_CODES

    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return True

    # Check common HTTP transport exceptions without requiring direct imports.
    exc_module = type(exc).__module__
    exc_name = type(exc).__name__
    if exc_module.startswith("httpx") and exc_name in {
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "NetworkError",
        "TransportError",
    }:
        return True
    return (
        exc_module.startswith("qdrant_client")
        and exc_name == "ResponseHandlingException"
    )


def upsert_points(
    client: QdrantClient,
    collection_name: str,
    points: Sequence[models.PointStruct],
    *,
    max_attempts: int = DEFAULT_MAX_UPSERT_ATTEMPTS,
    base_backoff_s: float = DEFAULT_BACKOFF_BASE_S,
    backoff_cap_s: float = DEFAULT_BACKOFF_CAP_S,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Upsert a non-empty batch of points with wait=True and bounded retries.

    Retries only transient transport errors, HTTP 429, and transient 5xx responses,
    up to max_attempts total attempts.
    """
    if not points:
        raise ValueError("Cannot upsert an empty batch of points.")
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    batch = list(points)
    for attempt in range(1, max_attempts + 1):
        try:
            client.upsert(
                collection_name=collection_name,
                points=batch,
                wait=True,
            )
            return len(batch)
        except Exception as exc:
            if attempt >= max_attempts or not _is_retryable_error(exc):
                raise
            delay = min(backoff_cap_s, base_backoff_s * (2 ** (attempt - 1)))
            logger.warning(
                "Transient error during upsert (attempt %d/%d, retrying in %.2fs): %s",
                attempt,
                max_attempts,
                delay,
                type(exc).__name__,
            )
            sleep_fn(delay)

    return 0  # pragma: no cover
