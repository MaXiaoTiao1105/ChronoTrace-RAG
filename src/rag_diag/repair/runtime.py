"""Connect the same repair controller to baseline and fault replay."""
from rag_diag.diagnosis.fact_graph import build_fact_graph
from rag_diag.diagnosis.root_cause import diagnose
from rag_diag.repair.controller import RepairController


def repair_run(store, run_id, catalog, generator, *, retrieve_new=None, new_index_id=None,
               new_index_passage_ids=None):
    run = store.get(run_id)
    q = run["question"]
    eligible = [p for p in catalog if p["doc_id"] == q["doc_id"] and p["snapshot_date"] <= q["as_of"]]
    if not eligible:
        expected = {}
    else:
        expected = build_fact_graph(q, max(eligible, key=lambda p: p["snapshot_date"]))

    def apply(plan, state):
        if plan["cause"] == "stale_index":
            if retrieve_new is None:
                return {}
            candidates, context = retrieve_new()
            return {"index_version": new_index_id, "index_passage_ids": new_index_passage_ids,
                    "candidates": candidates, "context": context}
        # Restore only recorded candidate evidence; never read a fault label/support ID.
        support = [p for p in state.get("candidates", []) if p.get("id") == expected.get("passage_id")]
        return {"context": support}

    diagnosis = diagnose(run, catalog, semantic_result=store.lookup("verification-" + run_id))
    return RepairController(store,
        lambda question, context, messages, mode: generator.generate_messages(messages, context),
        apply, verifier=getattr(generator, "verifier", None)).run({**run, "run_id": run_id, "expected_fact_graph": expected,
                    "require_citation": False, "diagnosis": diagnosis})
