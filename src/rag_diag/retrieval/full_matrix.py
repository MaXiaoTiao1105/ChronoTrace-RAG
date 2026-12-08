"""Exact GPU retrieval with deterministic passage-ID tie breaking."""

import torch

from rag_diag.retrieval.exact import ExactIndex


def search(query: torch.Tensor, vectors: torch.Tensor, passages: list[dict],
           as_of: str, k: int = 5) -> list[dict]:
    """Compatibility entry point for exact retrieval of one query."""
    if query.ndim == 1:
        query = query.unsqueeze(0)
    return ExactIndex(vectors, passages).search(query, [as_of], k).candidates[0]


def select_context(candidates: list[dict], catalog: list[dict], as_of: str,
                   doc_id: str) -> list[dict]:
    latest = {}
    for p in catalog:
        if p["snapshot_date"] <= as_of:
            latest[p["doc_id"]] = max(latest.get(p["doc_id"], ""), p["snapshot_date"])
    return [p for p in candidates if p["doc_id"] == doc_id
            and p["snapshot_date"] == latest[p["doc_id"]]]
