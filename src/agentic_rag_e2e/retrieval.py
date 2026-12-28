"""Hybrid Qdrant retrieval with native Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from agentic_rag_e2e.embeddings import HybridEmbedder
from agentic_rag_e2e.qdrant_store import (
    DEFAULT_COLLECTION,
    DENSE_VECTOR_NAME,
    SOURCE_METADATA_FIELD,
    SPARSE_VECTOR_NAME,
    create_qdrant_client,
    load_qdrant_settings,
    validate_collection,
)

if TYPE_CHECKING:
    from qdrant_client import QdrantClient, models

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 10
DEFAULT_CANDIDATE_LIMIT = 50
EXCERPT_LENGTH = 240

SearchMode = Literal["hybrid", "dense"]


@dataclass(frozen=True)
class SearchResult:
    """Single ranked retrieval result with citation-ready metadata."""

    rank: int
    chunk_id: str
    score: float
    content: str
    metadata: dict[str, Any]
    start_index: int
    end_index: int

    @property
    def source(self) -> str | None:
        value = self.metadata.get("source")
        return value if isinstance(value, str) else None

    @property
    def page_num(self) -> int | None:
        value = self.metadata.get("page_num")
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    @property
    def section_path(self) -> list[str] | None:
        value = self.metadata.get("section_path")
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return value
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "score": self.score,
            "content": self.content,
            "metadata": self.metadata,
            "start_index": self.start_index,
            "end_index": self.end_index,
        }


@dataclass(frozen=True)
class SearchResponse:
    """Ranked retrieval response along with the search mode actually executed."""

    mode: SearchMode
    results: list[SearchResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "results": [r.to_dict() for r in self.results],
        }


def _parse_scored_point(rank: int, point: Any) -> SearchResult:
    point_id = getattr(point, "id", None)
    if point_id is None:
        raise ValueError(f"Stored point at rank {rank} is missing 'id'.")
    chunk_id = str(point_id)

    score = getattr(point, "score", None)
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"Stored point {chunk_id!r} returned an invalid score.")  # noqa: TRY004

    payload = getattr(point, "payload", None)
    if not isinstance(payload, dict):
        raise ValueError(f"Stored point {chunk_id!r} has missing or non-object payload.")  # noqa: TRY004

    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"Stored point {chunk_id!r} has missing or blank 'content'.")

    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Stored point {chunk_id!r} has missing or non-object 'metadata'.")  # noqa: TRY004

    start_index = payload.get("start_index")
    end_index = payload.get("end_index")
    if isinstance(start_index, bool) or not isinstance(start_index, int) or start_index < 0:
        raise ValueError(f"Stored point {chunk_id!r} has invalid 'start_index'.")
    if isinstance(end_index, bool) or not isinstance(end_index, int) or end_index < start_index:
        raise ValueError(f"Stored point {chunk_id!r} has invalid 'end_index'.")

    return SearchResult(
        rank=rank,
        chunk_id=chunk_id,
        score=float(score),
        content=content,
        metadata=metadata,
        start_index=start_index,
        end_index=end_index,
    )


def _build_source_filter(source: str | None) -> models.Filter | None:
    if source is None:
        return None
    from qdrant_client import models

    return models.Filter(
        must=[
            models.FieldCondition(
                key=SOURCE_METADATA_FIELD,
                match=models.MatchValue(value=source),
            )
        ]
    )


def search(
    query: str,
    client: QdrantClient,
    embedder: HybridEmbedder,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    top_k: int = DEFAULT_TOP_K,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    source: str | None = None,
) -> SearchResponse:
    """Run hybrid dense+sparse RRF search (or dense-only if query has no lexical tokens)."""
    from qdrant_client import models

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query text must be a nonblank string.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if candidate_limit < top_k:
        raise ValueError(
            f"candidate_limit ({candidate_limit}) must be greater than or equal to top_k ({top_k})."
        )
    if source is not None and not source.strip():
        raise ValueError("source filter must not be blank.")

    # Validate collection schema before loading/running inference or querying.
    validate_collection(
        client,
        collection_name,
        dense_dimension=embedder.dense_dimension,
    )

    hybrid_query = embedder.embed_query(query)
    source_filter = _build_source_filter(source)

    if hybrid_query.sparse.indices:
        mode: SearchMode = "hybrid"
        response = client.query_points(
            collection_name=collection_name,
            prefetch=[
                models.Prefetch(
                    query=hybrid_query.dense,
                    using=DENSE_VECTOR_NAME,
                    limit=candidate_limit,
                    filter=source_filter,
                ),
                models.Prefetch(
                    query=hybrid_query.sparse,
                    using=SPARSE_VECTOR_NAME,
                    limit=candidate_limit,
                    filter=source_filter,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
    else:
        mode = "dense"
        logger.info("Query has no lexical tokens; executing dense-only search.")
        response = client.query_points(
            collection_name=collection_name,
            query=hybrid_query.dense,
            using=DENSE_VECTOR_NAME,
            query_filter=source_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )

    results = [
        _parse_scored_point(rank, point)
        for rank, point in enumerate(response.points, start=1)
    ]
    return SearchResponse(mode=mode, results=results)


def _format_excerpt(text: str, max_length: int = EXCERPT_LENGTH) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_length:
        return compact
    return compact[: max_length - 3].rstrip() + "..."


def _print_text_results(response: SearchResponse) -> None:
    if response.mode == "hybrid":
        print("Mode: hybrid (RRF ranking score; not a probability or cosine similarity)")
    else:
        print("Mode: dense (no lexical tokens in query; cosine similarity score)")

    if not response.results:
        print("No matching chunks found.")
        return

    for item in response.results:
        source_label = item.source if item.source is not None else "<missing source>"
        page_label = str(item.page_num) if item.page_num is not None else "<none>"
        section_label = (
            " > ".join(item.section_path) if item.section_path else "<none>"
        )
        print(
            f"[{item.rank}] score={item.score:.6f} | source={source_label} "
            f"| page={page_label} | section={section_label}"
        )
        print(f"    {_format_excerpt(item.content)}")


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {raw!r}") from exc
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return value


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for rag-search."""
    parser = argparse.ArgumentParser(
        description=(
            "Search indexed document chunks using hybrid Qwen3 dense + BM25 sparse "
            "retrieval fused with Qdrant native RRF."
        ),
    )
    parser.add_argument(
        "query",
        help="Search question (quoted string).",
    )
    parser.add_argument(
        "--top-k",
        type=_positive_int,
        default=DEFAULT_TOP_K,
        help=f"Maximum number of results to return (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--candidate-limit",
        type=_positive_int,
        default=DEFAULT_CANDIDATE_LIMIT,
        help=f"Per-branch prefetch limit for RRF fusion (default: {DEFAULT_CANDIDATE_LIMIT}).",
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Optional exact filter on metadata.source (relevance filter, not authorization).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output only a JSON object with mode and full results to stdout.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING if args.json else logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        settings = load_qdrant_settings()
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        sys.exit(1)

    client = create_qdrant_client(settings)
    try:
        embedder = HybridEmbedder(show_progress_bar=False)
        response = search(
            args.query,
            client=client,
            embedder=embedder,
            collection_name=settings.collection_name,
            top_k=args.top_k,
            candidate_limit=args.candidate_limit,
            source=args.source,
        )
    except Exception as exc:  # noqa: BLE001 - CLI reports errors cleanly and exits nonzero.
        logger.error("Search failed: %s", exc)
        sys.exit(1)
    finally:
        client.close()

    if args.json:
        print(json.dumps(response.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_text_results(response)


if __name__ == "__main__":
    main()
