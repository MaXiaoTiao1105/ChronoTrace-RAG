"""Trace requests scoped to a document and its applicable snapshot."""

from collections import Counter

from rag_diag.diagnosis.root_cause import diagnose


def applicable_passages(run, catalog):
    question = run.get("question") or {}
    return sorted((p for p in catalog if p.get("doc_id") == question.get("doc_id")
                   and p.get("snapshot_date") and p["snapshot_date"] <= (question.get("as_of") or "")),
                  key=lambda p: p["snapshot_date"])


def document_impact(store, doc_id: str, version: str | None = None) -> dict:
    requests = []
    catalogs = {}
    counts = Counter()
    for run_id, run in store.document_runs(doc_id):
        question = run["question"]
        catalog_id = run.get("catalog_id", "catalog")
        if catalog_id not in catalogs:
            catalogs[catalog_id] = store.lookup(catalog_id, {}).get("passages", [])
        eligible = applicable_passages(run, catalogs[catalog_id])
        applicable = eligible[-1]["snapshot_date"] if eligible else None
        if version is not None and applicable != version:
            continue
        diagnosis = diagnose(run, eligible, semantic_result=store.lookup("verification-" + run_id))
        counts[diagnosis["cause"]] += 1
        requests.append({
            "run_id": run_id, "question_id": question.get("id"), "as_of": question.get("as_of"),
            "question": question.get("text"), "prompt_version": run.get("prompt_version"),
            "applicable_version": applicable, "answer": run.get("answer"),
            "index_version": run.get("index_version"), "candidates": run.get("candidates"),
            "context": run.get("context"), "diagnosis": diagnosis,
        })
    return {"doc_id": doc_id, "version": version, "request_count": len(requests),
            "counts_by_cause": dict(counts), "requests": requests}
