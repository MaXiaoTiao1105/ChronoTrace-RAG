"""Small, auditable controller for fact-graph repair and bounded retries."""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable

from rag_diag.diagnosis.fact_graph import validate_answer_graph
from rag_diag.repair.prompt import build_repair_prompt

MAX_RETRIES = 2


def plan_repair(cause: str, *, evidence: dict | None = None) -> dict:
    """Choose the smallest action that can address a diagnosed cause."""
    actions = {
        "stale_index": "switch_to_new_index",
        "context_omission": "restore_expected_context",
        "generation_conflict": "regenerate_answer",
        "citation_only": "repair_citation",
    }
    action = actions.get(cause)
    if action is None:
        return {"cause": cause, "action": "review", "retryable": False,
                "reason": "No deterministic repair is supported by the evidence.",
                "evidence": evidence or {}}
    return {"cause": cause, "action": action, "retryable": True,
            "fast_path": cause == "citation_only", "evidence": evidence or {}}


def _failure_reasons(check: dict) -> list[str]:
    reasons = check.get("reasons") or []
    return [str(reason) for reason in reasons] or ["fact_check_failed"]


class RepairController:
    """Run repair attempts while keeping every decision in the supplied Store.

    ``generate`` receives ``(question, context, prompt, mode)`` and may return a
    normal Generator result dictionary. ``apply_action`` receives a plan and the
    current request and returns updated ``context``, ``candidates`` and optional
    index metadata. Both callbacks are intentionally small to keep retrieval and
    model implementations independent from the controller.
    """

    def __init__(self, store, generate: Callable, apply_action: Callable | None = None,
                 *, max_retries: int = MAX_RETRIES):
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        self.store = store
        self.generate = generate
        self.apply_action = apply_action or (lambda plan, request: request)
        self.max_retries = min(max_retries, MAX_RETRIES)

    def run(self, request: dict) -> dict:
        """Repair a request after an initial fact check and return its final record."""
        request = dict(request)
        root_id = request.get("run_id") or uuid.uuid4().hex
        question = request["question"]
        expected = request["expected_fact_graph"]
        answer = request.get("answer", "")
        check = request.get("fact_check") or validate_answer_graph(
            question, expected, answer, request.get("cited_passage_ids"))
        request["fact_check"] = check
        candidates = list(request.get("candidates") or [])
        context = list(request.get("context") or [])
        attempts: list[dict] = []
        all_answers = [{"attempt": 0, "answer": answer, "fact_check": check}]
        status = check.get("status", "review")

        if status == "pass":
            self.store.put(f"repair-acceptance-{root_id}", "repair_acceptance", {
                "run_id": root_id, "attempt": 0, "fact_check": check,
                "final_status": "pass"}, root_id)
            return {**request, "run_id": root_id, "attempts": attempts,
                    "all_answers": all_answers, "final_status": "pass"}

        cause = request.get("diagnosis", {}).get("cause") or self._cause_from_check(check)
        for attempt in range(1, self.max_retries + 1):
            plan = plan_repair(cause, evidence=request.get("diagnosis", {}).get("evidence"))
            retry_reason = {"cause": cause, "reasons": _failure_reasons(check)}
            action_record = {"repair_plan": plan, "repair_action": plan["action"],
                             "attempt": attempt, "retry_reason": retry_reason}
            self.store.put(f"repair-plan-{root_id}-{attempt}", "repair_plan",
                           action_record, root_id)
            if not plan["retryable"]:
                break
            updated = self.apply_action(plan, {**request, "context": context,
                                               "candidates": candidates, "attempt": attempt})
            updated = updated or {}
            context = list(updated.get("context", context))
            candidates = list(updated.get("candidates", candidates))
            prompt = build_repair_prompt(question, expected, _failure_reasons(check),
                                         updated.get("citation_formats"), context)
            mode = "citation-only" if plan.get("fast_path") else "repair"
            started = time.perf_counter()
            generated = self.generate(question, context, prompt, mode)
            generation_time = time.perf_counter() - started
            generated = dict(generated or {})
            answer = generated.get("answer", "")
            check = validate_answer_graph(question, expected, answer,
                                          generated.get("cited_passage_ids"))
            attempt_record = {**action_record, "generation_time": generation_time,
                              "fact_check": check, "answer": answer,
                              "prompt": prompt, "candidates": candidates,
                              "context": context}
            attempts.append(attempt_record)
            all_answers.append({"attempt": attempt, "answer": answer,
                                "fact_check": check})
            child_id = f"repair-attempt-{root_id}-{attempt}"
            self.store.put(child_id, "repair_attempt", attempt_record, root_id)
            if check.get("status") == "pass":
                self.store.put(f"repair-acceptance-{root_id}", "repair_acceptance", {
                    "run_id": root_id, "attempt": attempt, "fact_check": check,
                    "final_status": "pass", "all_answers": all_answers}, root_id)
                status = "pass"
                break
            cause = request.get("diagnosis", {}).get("cause") or self._cause_from_check(check)
        else:
            status = "review"

        if status != "pass":
            status = "review"
            self.store.put(f"repair-review-{root_id}", "repair_review", {
                "run_id": root_id, "attempts": attempts, "all_answers": all_answers,
                "final_status": status, "last_fact_check": check}, root_id)
        return {**request, "run_id": root_id, "answer": answer, "context": context,
                "candidates": candidates, "fact_check": check, "attempts": attempts,
                "all_answers": all_answers, "final_status": status}

    @staticmethod
    def _cause_from_check(check: dict) -> str:
        reasons = set(check.get("reasons") or [])
        return "citation_only" if reasons == {"unsupported_citation"} else "review"
