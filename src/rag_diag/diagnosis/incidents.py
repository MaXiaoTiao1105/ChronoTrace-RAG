"""Group independently diagnosed requests by observed version change."""

import hashlib
import json

from rag_diag.diagnosis.impact import applicable_passages
from rag_diag.diagnosis.root_cause import diagnose
from rag_diag.generation.prompts import STALE_BIAS


ACTIONS = {
    "stale_index": ("index", "partial_rebuild_index"),
    "retrieval_miss": ("retrieval", "review_retrieval"),
    "context_omission": ("context", "adjust_context"),
    "generation_conflict": ("generation", "regenerate"),
}


def consolidate_incidents(store):
    groups = {}
    catalogs = {}
    for row in store.records(kind="run"):
        run, rid = row["payload"], row["id"]
        key = run.get("catalog_id", "catalog")
        if key not in catalogs:
            catalogs[key] = store.lookup(key, {}).get("passages", [])
        passages = applicable_passages(run, catalogs[key])
        result = diagnose(run, passages, semantic_result=store.lookup("verification-" + rid))
        cause = result["cause"]
        if cause not in ACTIONS:
            continue
        stage, action = ACTIONS[cause]
        latest = passages[-1]
        change = {"doc_id": latest["doc_id"], "latest_snapshot": latest["snapshot_date"]}
        if cause == "stale_index":
            indexed = set(run["index_passage_ids"])
            change["stale_snapshot"] = max((p["snapshot_date"] for p in passages
                                            if p["id"] in indexed), default=None)
        elif cause == "generation_conflict":
            prompt = run.get("prompt_version")
            if run.get("injection_mode") == "simulated_output_replacement":
                change["injection_mode"] = run["injection_mode"]
            elif prompt == STALE_BIAS:
                change = {"prompt_version": prompt}
                action = "rollback_prompt"
            else:
                change["prompt_version"] = prompt
        else:
            change["index_version"] = run["index_version"]
            if cause == "context_omission":
                change["selected_versions"] = sorted(p.get("snapshot_date", "") for p in run["context"]
                                                     if p.get("doc_id") == latest["doc_id"])
        identity = json.dumps([cause, change], sort_keys=True).encode()
        iid = "incident-" + hashlib.sha256(identity).hexdigest()[:20]
        incident = groups.setdefault(iid, {
            "incident_id": iid, "root_cause": cause, "trigger_change": change,
            "earliest_stage": stage, "affected_run_ids": [], "suggested_action": action,
            "representative_evidence": {"run_id": rid, "expected_passage": latest["id"],
                                        "evidence": result["evidence"]},
        })
        incident["affected_run_ids"].append(rid)
    return list(groups.values())
