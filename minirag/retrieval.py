"""Query-time metadata filters and retrieval metrics."""
from __future__ import annotations

from qdrant_client import models


def build_filter(
    source: str | None = None, element_type: str | None = None, page: int | None = None
) -> models.Filter | None:
    """Qdrant filter on the metadata stored by chunk_elements (None if no criteria)."""
    must = [
        models.FieldCondition(key=f"metadata.{key}", match=models.MatchValue(value=value))
        for key, value in (("source", source), ("element_type", element_type), ("page", page))
        if value is not None
    ]
    return models.Filter(must=must) if must else None


def search(vector_store, query: str, k: int = 3, source=None, element_type=None, page=None):
    return vector_store.similarity_search(
        query, k=k, filter=build_filter(source, element_type, page)
    )


def reciprocal_rank(retrieved_ids: list, relevant_ids: set) -> float:
    for rank, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / rank
    return 0.0


def recall_at_k(retrieved_ids: list, relevant_ids: set, k: int) -> float:
    """1.0 if any relevant item is in the top k (each query has one gold passage)."""
    return float(any(r in relevant_ids for r in retrieved_ids[:k]))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
