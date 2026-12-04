"""Exact GPU retrieval with deterministic passage-ID tie breaking."""

import torch


def search(query: torch.Tensor, vectors: torch.Tensor, passages: list[dict],
           as_of: str, k: int = 5) -> list[dict]:
    if k < 1:
        raise ValueError("k must be positive")
    visible = sorted((i for i, p in enumerate(passages) if p["snapshot_date"] <= as_of),
                     key=lambda i: passages[i]["id"])
    if not visible:
        return []
    with torch.inference_mode():
        scores = (query.to("cuda") @ vectors[visible].to("cuda").T).flatten()
        # Stable sorting is deliberately used for the small exact baseline.
        ranks = torch.argsort(scores, descending=True, stable=True)[:k].cpu().tolist()
        values = scores.cpu().tolist()
    return [{**passages[visible[r]], "score": values[r], "rank": rank + 1}
            for rank, r in enumerate(ranks)]


def select_context(candidates: list[dict], catalog: list[dict], as_of: str,
                   doc_id: str) -> list[dict]:
    latest = {}
    for p in catalog:
        if p["snapshot_date"] <= as_of:
            latest[p["doc_id"]] = max(latest.get(p["doc_id"], ""), p["snapshot_date"])
    return [p for p in candidates if p["doc_id"] == doc_id
            and p["snapshot_date"] == latest[p["doc_id"]]]
