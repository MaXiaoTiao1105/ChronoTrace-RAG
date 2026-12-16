"""Evidence-directed repairs, at most two attempts, with append-only audit records."""
from __future__ import annotations

import re
import time
import uuid
from typing import Callable

from rag_diag.diagnosis.fact_graph import CITATION, validate_answer_graph, answer_graph, _citation_matches
from rag_diag.diagnosis.semantic import answer_body
from rag_diag.repair.prompt import build_repair_prompt
from rag_diag.trace.input import supporting_context

MAX_RETRIES = 2


def plan_repair(cause: str, *, evidence=None) -> dict:
    actions = {"stale_index": "switch_to_new_index",
               "context_omission": "restore_expected_context",
               "generation_conflict": "regenerate_answer",
               "citation_only": "repair_citation",
               "unit_only": "restore_unit",
               "extractive": "extract_answer_span"}
    action = actions.get(cause, "review")
    return {"cause": cause, "action": action, "retryable": action != "review",
            "fast_path": cause in {"citation_only", "unit_only", "extractive"}, "evidence": evidence or []}


class RepairController:
    """Callbacks apply operational actions and generate from the supplied messages.

    Requests must include the question, expected graph and operational diagnosis.
    Generation conflicts preserve context; citation fixes never call either callback.
    """
    def __init__(self, store, generate: Callable, apply_action: Callable | None = None,
                 *, max_retries=MAX_RETRIES, verifier=None):
        if not 0 <= max_retries <= MAX_RETRIES:
            raise ValueError("max_retries must be between zero and two")
        self.store, self.generate, self.apply_action = store, generate, apply_action
        self.max_retries = max_retries
        self.verifier = verifier

    def run(self, request: dict, *, initial_verification=None) -> dict:
        state = dict(request)
        root = state.get("run_id") or uuid.uuid4().hex
        q, expected = state["question"], state["expected_fact_graph"]
        state["run_id"] = root
        require_citation = state.get("require_citation", True)
        exact_citation = require_citation and state.get("require_exact_citation", self.verifier is not None)
        def validate(answer, *, verified=None):
            graph_check = validate_answer_graph(q, expected, answer, require_citation=require_citation)
            if exact_citation:
                citations = list(CITATION.finditer(answer))
                sources = expected.get("evidence_passages")
                allowed = {p["id"] for p in sources} if sources is not None else {expected.get("passage_id")}
                if (not citations or citations[-1].end() != len(answer.rstrip())
                        or any(c[1] not in allowed for c in citations)):
                    graph_check["citation_check"] = {"status": "review", "reasons": ["exact_citation_required"]}
                    if "unsupported_citation" not in graph_check["reasons"]:
                        graph_check["reasons"].append("unsupported_citation")
                    if graph_check["status"] == "pass":
                        graph_check["status"] = "review"
            if self.verifier is None:
                return graph_check
            support = next(iter(supporting_context(state.get("context", []), expected)), None)
            semantic = {"status": "review", "reasons": ["applicable_evidence_missing"], "retryable": False}
            if support:
                semantic = verified if verified is not None else self.verifier(q, support, answer)
            status, reasons = semantic["status"], list(semantic["reasons"])
            if require_citation and status == "pass" and graph_check["citation_check"]["status"] != "pass":
                status, reasons = "review", ["unsupported_citation"]
            return {**graph_check, "status": status, "reasons": reasons,
                    "graph_audit": graph_check, "semantic": semantic}
        check = validate(state.get("answer", ""), verified=initial_verification)
        attempts, answers = [], []
        # Retain the input even if the caller did not persist a run record.
        self.store.put(f"repair-input-{root}", "repair_input", state, root)
        answers.append({"attempt": 0, "answer": state.get("answer", ""), "fact_check": check})
        structural = state.get("diagnosis", {}).get("cause")
        contrastive_conflict = structural == "generation_conflict" and any(
            isinstance(e, dict) and e.get("verification_mode") == "contrastive"
            for e in state["diagnosis"].get("evidence", []))
        status = "review"
        grounded = bool(supporting_context(state.get("context", []), expected))
        if grounded and check["status"] == "pass" and structural in {None, "no_version_fault_detected", "generation_conflict"}:
            status = "pass"
        else:
            attempt_limit = self.max_retries + bool(self.max_retries and exact_citation)
            for attempt in range(1, attempt_limit + 1):
                reasons = check["reasons"]
                context = state.get("context") or []
                supporting = supporting_context(context, expected)
                sources = expected.get("evidence_passages")
                citation_id = expected.get("passage_id") if sources is None else (
                    sources[0]["id"] if len(sources) == 1 else None)
                citation_answer = None
                if exact_citation and reasons == ["unsupported_citation"] and citation_id and len(supporting) == 1:
                    original = state["answer"]
                    citation_tags = CITATION.findall(original)
                    body = CITATION.sub("", original).strip()
                    if body and not re.search(r"[\[\]]", body) and all(
                            _citation_matches(tag, expected) for tag in citation_tags):
                        normalized = f"{body} [{citation_id}]"
                        if answer_body(normalized).split() == answer_body(original).split():
                            citation_answer = normalized
                if structural in {"stale_index", "context_omission", "insufficient_evidence", "retrieval_miss"}:
                    cause = structural
                elif reasons == ["unsupported_citation"] and exact_citation:
                    cause = "citation_only" if citation_answer else "insufficient_evidence"
                elif self.verifier is not None:
                    cause = ("citation_only" if reasons == ["unsupported_citation"] else
                             "generation_conflict" if check["semantic"].get("retryable") or
                             (attempt == 1 and contrastive_conflict) else "insufficient_evidence")
                elif reasons == ["unit_mismatch"] and not check["observed"].get("unit") and expected.get("answer_span"):
                    cause = "unit_only"
                elif reasons == ["unsupported_citation"]:
                    cause = "citation_only"
                elif check["status"] == "review":
                    # Only explicit, uniquely anchored spans can be rendered without a model.
                    cause = "extractive" if expected.get("answer_span") else "insufficient_evidence"
                else:
                    cause = "extractive" if attempt > 1 and expected.get("answer_span") else "generation_conflict"
                if attempt > self.max_retries and cause != "citation_only":
                    break
                plan = plan_repair(cause, evidence=state.get("diagnosis", {}).get("evidence"))
                decision = {"repair_plan": plan, "repair_action": plan["action"],
                            "attempt": attempt, "retry_reason": reasons}
                self.store.put(f"repair-plan-{root}-{attempt}", "repair_plan", decision, root)
                if not plan["retryable"]:
                    break
                if cause in {"stale_index", "context_omission"}:
                    if self.apply_action is None:
                        break
                    state.update(self.apply_action(plan, state))
                    structural = "no_version_fault_detected"
                context = state.get("context") or []
                supporting = supporting_context(context, expected)
                if not supporting:
                    break
                prompt, generation_time = None, 0.0
                reused_verification = None
                if cause == "citation_only":
                    if citation_answer is None:
                        body = CITATION.sub("", state["answer"]).strip()
                        citation_answer = f'{body} [{expected["passage_id"]}]'
                    reused_verification = check.get("semantic")
                    generated = {"answer": citation_answer,
                                 "prompt_version": "citation-normalization-v1"}
                elif cause == "unit_only":
                    body = re.sub(r"\[[^\[\]]+\]", "", state["answer"]).strip().rstrip(".")
                    labels = re.findall(r"\[[^\[\]]+\]", state["answer"])
                    generated = {"answer": " ".join([f'{body} {expected["unit"]}', *labels]), "prompt_version": "unit-restoration-v1"}
                elif cause == "extractive":
                    span = expected["answer_span"]
                    if expected["evidence_text"][span["start"]:span["end"]] != span["text"]:
                        break
                    generated = {"answer": f'{span["text"]} [{expected["passage_id"]}]',
                                 "source_span": span, "prompt_version": "evidence-span-v1"}
                else:
                    prompt = build_repair_prompt(q, expected, reasons, context=context,
                                                 previous_answer=state.get("answer", ""),
                                                 semantic_check=check.get("semantic"), require_citation=exact_citation)
                    start = time.perf_counter()
                    generated = self.generate(q, context, prompt, "repair")
                    generation_time = time.perf_counter() - start
                # Recompute citation metadata after deterministic edits as well as generation.
                citations = answer_graph(q, generated.get("answer", ""))["citations"]
                generated.update(citations=citations,
                                 unknown_citations=[c for c in citations if not _citation_matches(c, expected)],
                                 cited_passage_ids=([p["id"] for p in expected["evidence_passages"] if p["id"] in citations]
                                    if expected.get("evidence_passages") is not None else
                                    [expected["passage_id"]] if any(_citation_matches(c, expected) for c in citations) else []))
                state.update(generated)
                check = validate(state.get("answer", ""), verified=reused_verification)
                record = {**decision, **generated, "question": q, "context": context,
                          "index_version": state.get("index_version"),
                          "index_passage_ids": state.get("index_passage_ids"),
                          "candidates": state.get("candidates", []), "prompt_messages": prompt,
                          "generation_time": generation_time, "fact_check": check}
                if reused_verification is not None:
                    record["reused_semantic_verification"] = True
                self.store.put(f"repair-attempt-{root}-{attempt}", "repair_attempt", record, root)
                attempts.append(record)
                answers.append({"attempt": attempt, "answer": state["answer"], "fact_check": check})
                if check["status"] == "pass":
                    status = "pass"
                    break
                # Do not spend another model call when it changed neither answer nor reasons.
                if (not expected.get("answer_span") and answers[-1]["answer"] == answers[-2]["answer"]
                        and answers[-1]["fact_check"]["reasons"] == answers[-2]["fact_check"]["reasons"]):
                    break
                # Identical deterministic output cannot improve on a second identical call.
                if len(answers) > 2 and answers[-1]["answer"] == answers[-2]["answer"]:
                    break
        result = {**state, "fact_check": check, "attempts": attempts,
                  "all_answers": answers, "final_status": status,
                  "evidence_support": {"passage_id": expected.get("passage_id"),
                      "passage_ids": [p["id"] for p in expected.get("evidence_passages", [])],
                      "grounded_in_context": bool(supporting_context(state.get("context", []), expected)),
                      "answer_span": expected.get("answer_span"), "binding": expected.get("binding")}}
        self.store.put(f"repair-final-{root}",
                       "repair_acceptance" if status == "pass" else "repair_review", result, root)
        return result
