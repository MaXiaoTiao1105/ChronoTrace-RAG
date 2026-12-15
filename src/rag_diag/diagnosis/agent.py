"""Read-only evidence tools and request-scoped, auditable remediation."""

import json
import time
import uuid

from rag_diag.diagnosis.impact import applicable_passages, document_impact
from rag_diag.diagnosis.incidents import ACTIONS, consolidate_incidents
from rag_diag.diagnosis.root_cause import diagnose
from rag_diag.generation.prompts import PROMPT_VERSION, STALE_BIAS
from rag_diag.repair.prompt import rollback_prompt


def get_index_snapshot(store, run_id):
    run = store.lookup(run_id, {})
    version = run.get("index_version")
    catalog_id = run.get("catalog_id", "catalog")
    catalog = store.lookup(catalog_id, {}).get("passages", [])
    snapshot = store.lookup(version, {})
    return {"question": run.get("question"), "index_version": version,
            "index_passage_ids": run.get("index_passage_ids"), "catalog_id": catalog_id,
            "eligible": applicable_passages(run, catalog),
            "snapshot": {k: snapshot.get(k) for k in ("vector_rows", "vector_file", "parent_index_version")},
            "snapshot_ids": [p["id"] for p in snapshot.get("passages", [])] if snapshot else None}


def get_retrieval_candidates(store, run_id):
    return {"candidates": store.lookup(run_id, {}).get("candidates")}


def get_final_context(store, run_id):
    return {"context": store.lookup(run_id, {}).get("context")}


def get_answer_and_citations(store, run_id):
    run = store.lookup(run_id, {})
    return {**{key: run.get(key) for key in ("answer", "citations", "cited_passage_ids", "prompt_version")},
            "verification": store.lookup("verification-" + run_id) if run_id else None}


def query_document_impact(store, doc_id):
    return document_impact(store, doc_id)


def list_incidents(store):
    return consolidate_incidents(store)


STAGES = (get_index_snapshot, get_retrieval_candidates, get_final_context, get_answer_and_citations)
TOOLS = {tool.__name__: tool for tool in (*STAGES, query_document_impact, list_incidents)}
REASONS = {
    "question": "需要请求及文档日期才能确定适用版本",
    "applicable_passage": "需要截至提问日期的文档快照才能判断版本滞后",
    "index_version": "需要索引版本才能定位变更及回滚目标",
    "index_passage_ids": "需要索引段落清单区分索引滞后与检索遗漏",
    "candidates": "需要候选段落区分检索遗漏与上下文丢段",
    "context": "需要实际上下文区分丢段与生成冲突",
    "answer": "需要模型回答才能核对新旧条款",
    "citations": "需要引用记录才能核对生成依据",
    "prompt_version": "需要提示词版本才能确认可回退配置",
}


def _propose(state):
    missing = [k for k in ("question", "index_version", "index_passage_ids", "candidates",
                           "context", "answer", "citations", "prompt_version") if state.get(k) is None]
    if any(not p.get("text") for p in state.get("context") or [] if isinstance(p, dict)):
        missing.append("context.text")
    if state["eligible"] and not state["eligible"][-1].get("text"):
        missing.append("applicable_passage.text")
    result = diagnose(state, state["eligible"], semantic_result=state["verification"])
    missing.extend(k for k in result.get("missing_fields", []) if k not in missing)
    if state["snapshot_ids"] is not None and set(state["snapshot_ids"]) != set(state["index_passage_ids"] or []):
        missing.append("index_passage_ids.consistent_with_snapshot")
    if missing:
        return {"cause": "insufficient_evidence", "missing_fields": missing,
                "needed_evidence": {k: REASONS[k.split(".")[0]] for k in missing}}
    cause = result["cause"]
    if cause not in ACTIONS:
        return result
    stage, action = ACTIONS[cause]
    proposal = {"action": action, "stage": stage, "expected_passage": result["expected_passage"]}
    if cause == "generation_conflict" and state["prompt_version"] == STALE_BIAS:
        proposal.update(action="rollback_prompt", prompt_version=PROMPT_VERSION)
    if cause == "stale_index":
        proposal.update(parent_index_version=state["index_version"])
    if cause == "context_omission":
        latest = state["eligible"][-1]
        if not any(p["id"] == latest["id"] and p.get("text") == latest.get("text") for p in state["candidates"]):
            return {"cause": "insufficient_evidence", "missing_fields": ["candidates.text"],
                    "needed_evidence": {"candidates.text": "需要与最新版条款一致的候选原文才能恢复上下文"}}
        proposal["context"] = [latest]
    return {**result, "proposal": proposal}


def _apply(store, run_id, state, proposal):
    action = proposal["action"]
    doc_id = state["question"]["doc_id"]
    if action == "partial_rebuild_index":
        from rag_diag.repair.index_ops import partial_rebuild_index
        return partial_rebuild_index(store, state["index_version"], doc_id,
                                     catalog_id=state["catalog_id"], run_id=run_id)
    if action == "rollback_prompt":
        return rollback_prompt(store, run_id)
    if action == "adjust_context":
        repair = {"repair_id": "repair-" + uuid.uuid4().hex, "doc_id": doc_id,
                  "action": action, "context": proposal["context"], "rollback_context": state["context"],
                  "rollback_run_id": run_id, "prompt_version": state["prompt_version"]}
        store.put(repair["repair_id"], "repair", repair, run_id)
        return repair
    return None


def investigate_and_propose(store, instruction, *, run_id=None, doc_id=None, generator=None, apply=False):
    if bool(run_id) == bool(doc_id) or not instruction.strip():
        raise ValueError("Provide an instruction and exactly one run_id or doc_id")
    audit = {"investigation_id": "investigation-" + uuid.uuid4().hex, "instruction": instruction,
             "mode": "llm" if generator else "offline", "dry_run": not apply,
             "target": {"run_id": run_id, "doc_id": doc_id}, "steps": []}

    def call(tool, **params):
        start = time.perf_counter()
        output = tool(store, **params)
        refs = [f"{key}:{value}" for key, value in params.items()]
        if tool in STAGES and run_id:
            refs.extend(f"{run_id}#{key}" for key in output if output[key] is not None)
        if tool == get_index_snapshot:
            refs.extend([f'index:{output["index_version"]}', f'catalog:{output["catalog_id"]}'])
        elif tool == list_incidents:
            refs.extend(i["incident_id"] for i in output)
        elif tool == query_document_impact:
            refs.extend(r["run_id"] for r in output["requests"])
        elif tool == get_answer_and_citations and output["verification"]:
            refs.append("verification-" + run_id)
        audit["steps"].append({"tool": tool.__name__, "input": params, "output": output,
                               "elapsed_ms": (time.perf_counter() - start) * 1000, "evidence_refs": refs})
        return output

    related_run_ids = {run_id} if run_id else set()
    if doc_id:
        requests = call(query_document_impact, doc_id=doc_id)["requests"]
        related_run_ids = {request["run_id"] for request in requests}
        # Target the most recent affected request, without applying older changes in bulk.
        run_id = next((r["run_id"] for r in reversed(requests) if r["diagnosis"]["cause"] in ACTIONS),
                      requests[-1]["run_id"] if requests else None)
    state = {}
    order = []
    if generator:
        messages = [{"role": "system", "content": "Select read-only tools in order for this investigation. "
                     'Return JSON {"tools":["tool_name", ...]}. Available tools: ' + ", ".join(TOOLS)},
                    {"role": "user", "content": json.dumps({"instruction": instruction, "run_id": run_id},
                                                           ensure_ascii=False)}]
        start = time.perf_counter()
        audit["tool_plan"] = {"messages": messages}
        try:
            model = generator.generate_messages(messages, [], max_new_tokens=192, prompt_version="triage-tools-v1")
            audit["tool_plan"]["model_output"] = model
            from rag_diag.diagnosis.semantic import parse_object
            selected = parse_object(model["answer"]).get("tools")
            if isinstance(selected, list):
                order = [TOOLS[t] for t in selected if isinstance(t, str) and t in TOOLS]
        except (KeyError, ValueError, TypeError, RuntimeError) as error:
            audit["tool_plan"]["fallback"] = str(error)
        audit["tool_plan"]["elapsed_ms"] = (time.perf_counter() - start) * 1000
    for tool in dict.fromkeys([*order, *STAGES, list_incidents]):
        if tool in STAGES:
            if tool == get_index_snapshot and "question" in state:
                continue
            state.update(call(tool, run_id=run_id))
        elif tool == list_incidents:
            incidents = call(tool)
        else:
            if "question" not in state:
                state.update(call(get_index_snapshot, run_id=run_id))
            target = doc_id or (state.get("question") or {}).get("doc_id")
            if target and not doc_id:
                call(tool, doc_id=target)
    incident_fields = ("incident_id", "affected_run_ids", "trigger_change", "suggested_action")
    audit["related_incidents"] = [
        {field: incident[field] for field in incident_fields}
        for incident in incidents
        if related_run_ids.intersection(incident["affected_run_ids"])
        or (doc_id and incident["trigger_change"].get("doc_id") == doc_id)
    ]
    audit.update(run_id=run_id, doc_id=(state.get("question") or {}).get("doc_id", doc_id), **_propose(state))
    audit["applied"] = False
    if apply and audit.get("proposal"):
        try:
            action = _apply(store, run_id, state, audit["proposal"])
            if action:
                audit.update(applied=True, execution=action)
            else:
                audit["review_reason"] = "No supported automatic action for this evidence"
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            audit["review_reason"] = f"Cannot apply recorded change: {exc}"
    store.put(audit["investigation_id"], "agent_investigation", audit, run_id)
    return audit
