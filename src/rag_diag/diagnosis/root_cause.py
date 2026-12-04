"""Version diagnosis from operational evidence only, without reference answers."""


def diagnose(run: dict, catalog: list[dict]) -> dict:
    eligible = [p for p in catalog if p["doc_id"] == run["question"]["doc_id"]
                and p["snapshot_date"] <= run["question"]["as_of"]]
    if not eligible:
        return {"cause": "insufficient_evidence", "evidence": []}
    latest = max(eligible, key=lambda p: p["snapshot_date"])
    indexed = set(run["index_passage_ids"])
    candidate_ids = {p["id"] for p in run["candidates"]}
    context_ids = {p["id"] for p in run["context"]}
    if latest["id"] not in indexed:
        cause = "stale_index"
    elif latest["id"] not in candidate_ids:
        cause = "retrieval_miss"
    elif latest["id"] not in context_ids:
        cause = "context_omission"
    else:
        cause = "no_version_fault_detected"
    return {"cause": cause, "expected_passage": latest["id"],
            "evidence": [f'index:{run["index_version"]}',
                         {"candidate_ids": sorted(candidate_ids)},
                         {"context_ids": sorted(context_ids)}],
            "limitation": "Document-scoped prototype; generation correctness is not inferred."}
