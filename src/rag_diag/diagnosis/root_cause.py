"""Version diagnosis from operational evidence only, without reference answers."""

import re

from rag_diag.diagnosis.semantic import (
    VERIFIER_VERSION, answer_body, contrastive_candidate, previous_snapshot, support_input, valid_scores,
)

# Keep connected values together so that a shared endpoint or line number
# cannot by itself establish a conflict.
VALUE = r"\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?%?"
JOIN = r"(?:\s*[-–—:/]\s*|\s+(?:and|to)\s+|,\s+)"
GROUP = re.compile(rf"(?<![\w.]){VALUE}(?:{JOIN}{VALUE})*(?!\w|\.\d)", re.I)
CITATION = re.compile(r"\[[^\[\]]+\]")
SNAPSHOT_LABEL = re.compile(r"\bSnapshot:\s*\d{4}-\d{2}-\d{2}\b\.?", re.IGNORECASE)


def _value(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.casefold())
    return re.sub(r"\s*[-–—]\s*", "-", text)


def _generation_conflict(run: dict, latest: dict, eligible: list[dict]) -> dict | None:
    """Look for an outdated numeric expression in a single supplied passage."""
    context = run["context"]
    if len(context) != 1 or context[0].get("text") != latest.get("text") or not latest.get("text"):
        return None
    previous = max((p for p in eligible if p["snapshot_date"] < latest["snapshot_date"]),
                   key=lambda p: p["snapshot_date"], default=None)
    if previous is None or not previous.get("text"):
        return None
    before, after = previous["text"], latest["text"]
    if GROUP.split(before) != GROUP.split(after):
        return None
    body = SNAPSHOT_LABEL.sub("", CITATION.sub("", run.get("answer") or ""))
    if re.search(r"\b(not|never|previously|formerly|unknown)\b", body, re.I):
        return None
    observed = GROUP.findall(body)
    if len(observed) != 1:
        return None
    value = _value(observed[0])
    old_groups, new_groups = GROUP.findall(before), GROUP.findall(after)
    # A single shared endpoint can still be a correct answer on its own.
    if value in {_value(token) for token in re.findall(VALUE, after, re.I)}:
        return None
    if value in {_value(group) for group in new_groups}:
        return None
    matches = [(old, new) for old, new in zip(old_groups, new_groups, strict=True)
               if (_value(old) == value or value in {_value(token) for token in re.findall(VALUE, old, re.I)})
               and _value(new) != value
               and value not in {_value(token) for token in re.findall(VALUE, new, re.I)}]
    if len(matches) != 1:
        return None
    old, new = matches[0]
    old_position = next((m.start() for m in GROUP.finditer(before) if value in {_value(token) for token in re.findall(VALUE, m.group(), re.I)}), 0)
    qualifier = re.search(r"\b(at least|at most|more than|less than|over|under)\s*$",
                          before[:old_position], re.I)
    if qualifier and not re.search(r"\b" + qualifier[1] + r"\s+" + re.escape(observed[0]), body, re.I):
        return None
    return {"previous_passage": previous["id"], "context_passage": latest["id"],
            "old_value": old, "current_value": new, "observed_value": observed[0]}


def _verified_conflict(run, latest, result, *, previous=None):
    """Only a completed MiniCheck failure bound to the actual supplied passage."""
    scores = result.get("support_scores") or []
    claims = result.get("claims") or []
    bound = (bool(latest.get("text")) and result.get("version") == VERIFIER_VERSION
            and "claim_not_supported" in result.get("reasons", [])
            and result.get("evidence_passage_id") == latest["id"]
            and result.get("support_input") == support_input(latest)
            and any(p["id"] == latest["id"] and p.get("text") == latest["text"] for p in run["context"])
            and bool(run.get("answer")) and valid_scores(scores, claims))
    if not bound:
        return None
    if result.get("status") == "fail" and min(scores) <= 0.1:
        return {"verification_mode": "single_side"}
    if (not previous or result.get("status") not in {"review", "fail"}
            or result.get("previous_passage_id") != previous["id"]
            or result.get("old_support_input") != support_input(previous)
            or not contrastive_candidate(answer_body(run["answer"]))
            or not all(isinstance(claim, str) and claim.strip() for claim in claims)):
        return None
    old_scores, new_scores = result.get("old_support_scores"), result.get("model_support_scores")
    if not valid_scores(old_scores, claims) or not valid_scores(new_scores, claims):
        return None
    deltas = [old - new for old, new in zip(old_scores, new_scores, strict=True)]
    if result.get("contrastive_deltas") != deltas:
        return None
    matches = [{"claim": claim, "old_score": old, "new_score": new, "delta": delta}
               for claim, old, new, delta, effective in zip(claims, old_scores, new_scores, deltas, scores, strict=True)
               if old >= 0.8 and new <= 0.5 and delta >= 0.4 and effective <= 0.5]
    return {"verification_mode": "contrastive", "matched_claims": matches} if matches else None


def diagnose(run: dict, catalog: list[dict], *, semantic_result=None, contrastive=False) -> dict:
    question = run.get("question") or {}
    absent = ["question." + k for k in ("doc_id", "as_of") if not question.get(k)]
    if absent:
        return {"cause": "insufficient_evidence", "missing_fields": absent, "evidence": [],
                "used_semantic_verification": False}
    eligible = [p for p in catalog if p["doc_id"] == question["doc_id"]
                and p["snapshot_date"] <= question["as_of"]]
    if not eligible:
        return {"cause": "insufficient_evidence", "missing_fields": ["applicable_passage"],
                "evidence": [], "used_semantic_verification": False}
    latest = max(eligible, key=lambda p: p["snapshot_date"])
    missing = [field for field in ("index_version", "index_passage_ids", "candidates", "context")
               if run.get(field) is None]
    for field in ("candidates", "context"):
        if any(not isinstance(p, dict) or not p.get("id") for p in run.get(field) or []):
            return {"cause": "insufficient_evidence", "missing_fields": [field + ".id"],
                    "evidence": [], "used_semantic_verification": False}
    indexed = set(run.get("index_passage_ids") or [])
    candidate_ids = {p["id"] for p in run.get("candidates") or []}
    context_ids = {p["id"] for p in run.get("context") or []}
    evidence = []
    if "index_version" not in missing:
        evidence.append(f'index:{run["index_version"]}')
    if "index_passage_ids" not in missing:
        evidence.append({"expected_passage_in_index": latest["id"] in indexed})
    if "candidates" not in missing:
        evidence.append({"candidate_ids": sorted(candidate_ids)})
    if "context" not in missing:
        evidence.append({"context_ids": sorted(context_ids)})
    if missing:
        return {"cause": "insufficient_evidence", "expected_passage": latest["id"],
                "missing_fields": missing, "evidence": evidence, "used_semantic_verification": False}
    used_semantic_verification = False
    if latest["id"] not in indexed:
        cause = "stale_index"
    elif latest["id"] not in candidate_ids:
        cause = "retrieval_miss"
    elif latest["id"] not in context_ids:
        cause = "context_omission"
    else:
        conflict = _generation_conflict(run, latest, eligible)
        cause = "generation_conflict" if conflict else "no_version_fault_detected"
        if conflict:
            evidence.append({"numeric_version_conflict": conflict})
        elif semantic_result:
            previous = previous_snapshot(eligible, latest) if contrastive else None
            verified = _verified_conflict(run, latest, semantic_result, previous=previous)
            if verified:
                cause = "generation_conflict"
                evidence.append({"semantic_conflict": semantic_result, **verified})
                used_semantic_verification = True
    return {"cause": cause, "expected_passage": latest["id"], "evidence": evidence,
            "used_semantic_verification": used_semantic_verification,
            "limitation": "Document-scoped version chain with optional verified claim support"}


def diagnose_output(run: dict) -> dict:
    """Baseline that reviews the final answer and resolved citation fields."""
    body = CITATION.sub("", run.get("answer") or "").strip()
    if not body or body.rstrip(".").casefold() == "unknown":
        finding = "missing_or_abstained_answer"
    elif run.get("unknown_citations"):
        finding = "unresolved_citation"
    elif not run.get("citations"):
        finding = "missing_citation"
    else:
        finding = "no_output_anomaly"
    return {"finding": finding, "answer": run.get("answer"),
            "citations": run.get("citations", []), "unresolved_citations": run.get("unknown_citations", [])}
