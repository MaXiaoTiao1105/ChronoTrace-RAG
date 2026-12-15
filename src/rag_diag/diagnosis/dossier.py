"""Document history and paired outcomes from append-only operational evidence."""

import difflib
import uuid

from rag_diag.diagnosis.impact import document_impact
from rag_diag.diagnosis.incidents import ACTIONS, consolidate_incidents


def _changes(store, doc_id):
    changes = {}
    for record in store.records(kind="catalog"):
        snapshots = sorted((p for p in record["payload"]["passages"]
                            if p.get("doc_id") == doc_id and p.get("snapshot_date")),
                           key=lambda p: p["snapshot_date"])
        for before, after in zip(snapshots, snapshots[1:]):
            key = (before["id"], after["id"], before["text"], after["text"])
            diff = difflib.unified_diff(before["text"].splitlines(), after["text"].splitlines(),
                                        before["id"], after["id"], lineterm="")
            change = changes.setdefault(key, {"before": before, "after": after, "diff": "\n".join(diff),
                                              "catalog_ids": []})
            change["catalog_ids"].append(record["id"])
    return list(changes.values())


def _outcome(record, diagnosis=None):
    run = record["payload"]
    return {"record_id": record["id"], "answer": run.get("answer"),
            "index_version": run.get("index_version"), "prompt_version": run.get("prompt_version"),
            "check": run.get("fact_check", {}).get("status"), "cause": diagnosis,
            "final_status": run.get("final_status")}


def build_dossier(store, doc_id):
    impact = document_impact(store, doc_id)
    requests = {r["run_id"]: r for r in impact["requests"]}
    incidents = [i for i in consolidate_incidents(store)
                 if requests.keys() & set(i["affected_run_ids"])]
    runs = {r["id"]: r for r in store.records(kind="run")}
    actions = []
    origins = {}
    for kind in ("repair", "rollback", "repair_attempt"):
        for record in store.records(kind=kind):
            payload = record["payload"]
            parent = record["parent_id"]
            if (parent in requests or parent in origins or payload.get("doc_id") == doc_id
                    or payload.get("document") == doc_id):
                origins[record["id"]] = origins.get(parent, parent)
                actions.append({k: record[k] for k in ("id", "kind", "parent_id", "created_at")} |
                               {k: v for k, v in payload.items() if k in {
                                   "action", "repair_action", "index_version", "parent_index_version",
                                   "rollback_index_version", "rollback_context", "rollback_run_id",
                                   "from_index", "to_index", "rollback_index", "from_prompt_version",
                                   "prompt_version", "rollback_prompt_version", "context"}})
    actions.sort(key=lambda r: r["created_at"])
    affected = []
    pairs = {}
    for rid, request in requests.items():
        cause = request["diagnosis"]["cause"]
        if cause in ACTIONS or runs[rid]["payload"].get("fact_check", {}).get("status") == "fail":
            affected.append({k: request[k] for k in ("run_id", "question_id", "question", "as_of", "diagnosis")})
            pairs[rid] = {"question_id": request["question_id"], "before": _outcome(runs[rid], cause), "after": []}
    controls = {}
    action_by_id = {a["id"]: a for a in actions}
    # Older replays link only the post-change control to the repair.
    prior = {}
    for rid, record in runs.items():
        parent = record["parent_id"]
        stage = record["payload"].get("replay_stage")
        run = record["payload"]
        qid = run["question"].get("id")
        identity = (run.get("catalog_id"), qid, run["question"].get("as_of"))
        if not parent:
            prior[identity, run.get("index_version")] = record
        if not stage and parent in origins:
            action = action_by_id[parent]
            origin = origins[parent]
            if action.get("rollback_index") and run.get("index_version") == action["rollback_index"]:
                continue
            if (origin in requests and qid != requests[origin]["question_id"]
                    and action.get("to_index") == run.get("index_version")):
                before = prior.get((identity, action.get("from_index")))
                if before:
                    controls[parent, qid] = {"question_id": qid, "repair_id": parent,
                                             "before": _outcome(before), "after": _outcome(record)}
                continue
        if parent in origins and stage in ("control_before", "control_after"):
            control = controls.setdefault((parent, qid), {"question_id": qid, "repair_id": parent})
            control[stage.removeprefix("control_")] = _outcome(record)
            continue
        source = origins.get(parent, parent)
        if (source in pairs and rid in requests and qid == pairs[source]["question_id"]
                and stage != "rollback"):
            pairs[source]["after"].append(_outcome(record, requests[rid]["diagnosis"]["cause"]))
    for kind in ("repair_acceptance", "repair_review"):
        for record in store.records(kind=kind):
            source = record["parent_id"]
            if source in pairs and record["payload"].get("attempts"):
                pairs[source]["after"].append(_outcome(record))
    for control in controls.values():
        if "before" in control and "after" in control:
            control["answer_changed"] = control["before"]["answer"] != control["after"]["answer"]
    dossier = {"dossier_id": "dossier-" + uuid.uuid4().hex, "doc_id": doc_id,
               "changes": _changes(store, doc_id), "affected_questions": affected,
               "incidents": incidents, "actions": actions,
               "comparisons": {"affected": list(pairs.values()), "stable_controls": list(controls.values())}}
    store.put(dossier["dossier_id"], "dossier", dossier)
    return dossier
