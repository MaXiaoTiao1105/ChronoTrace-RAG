"""Connect the same repair controller to baseline and fault replay."""
from rag_diag.diagnosis.fact_graph import build_fact_graph
from rag_diag.diagnosis.root_cause import diagnose
from rag_diag.diagnosis.semantic import previous_snapshot
from rag_diag.repair.controller import RepairController
from rag_diag.trace.input import supporting_context


def repair_run(store, run_id, catalog, generator, *, retrieve_new=None, new_index_id=None,
               new_index_passage_ids=None, contrastive=False, require_citation=True):
    run = store.get(run_id)
    q = run["question"]
    eligible = [p for p in catalog if p["doc_id"] == q["doc_id"] and p["snapshot_date"] <= q["as_of"]]
    latest = max(eligible, key=lambda p: p["snapshot_date"], default=None)
    if latest is None:
        expected = {}
    else:
        expected = build_fact_graph(q, latest)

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

    verifier = getattr(generator, "verifier", None)
    verification_id = "verification-" + run_id
    check = store.lookup(verification_id)
    initial_verification = None
    if (contrastive and check is None and verifier and latest
            and len(supporting_context(run.get("context") or [], expected)) == 1):
        previous = previous_snapshot(eligible, latest)
        initial_verification = (verifier(q, latest, run["answer"], previous_passage=previous)
                                if previous else verifier(q, latest, run["answer"]))
        store.put(verification_id, "answer_verification", initial_verification, run_id)
        check = initial_verification
    diagnosis = diagnose(run, catalog, semantic_result=check, contrastive=contrastive)
    return RepairController(store,
        lambda question, context, messages, mode: generator.generate_messages(messages, context),
        apply, verifier=verifier).run({**run, "run_id": run_id, "expected_fact_graph": expected,
                    "require_citation": require_citation, "require_exact_citation": require_citation,
                    "diagnosis": diagnosis}, initial_verification=initial_verification)
