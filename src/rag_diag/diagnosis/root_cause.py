"""Version diagnosis from operational evidence only, without reference answers."""

from decimal import Decimal
import re


NUMBER = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?!\w|\.\d)")
CITATION = re.compile(r"\[[^\[\]]+\]")
SNAPSHOT_LABEL = re.compile(r"\bSnapshot:\s*\d{4}-\d{2}-\d{2}\b\.?", re.IGNORECASE)


def _numbers(text: str) -> list[Decimal]:
    return [Decimal(number.replace(",", "")) for number in NUMBER.findall(text)]


def _generation_conflict(run: dict, latest: dict, eligible: list[dict]) -> dict | None:
    """Look for a uniquely changed numeric value in a single supplied passage."""
    context = run["context"]
    if len(context) != 1 or context[0].get("text") != latest.get("text") or not latest.get("text"):
        return None
    previous = max((p for p in eligible if p["snapshot_date"] < latest["snapshot_date"]),
                   key=lambda p: p["snapshot_date"], default=None)
    if previous is None or not previous.get("text"):
        return None
    before, after = previous["text"], latest["text"]
    if NUMBER.split(before) != NUMBER.split(after):
        return None
    old_values, new_values = _numbers(before), _numbers(after)
    changes = [(old, new) for old, new in zip(old_values, new_values, strict=True) if old != new]
    if len(changes) != 1:
        return None
    old_value, new_value = changes[0]
    if old_value in new_values or new_value in old_values:
        return None
    answer_body = SNAPSHOT_LABEL.sub("", CITATION.sub("", run.get("answer") or ""))
    if _numbers(answer_body) != [old_value]:
        return None
    return {"previous_passage": previous["id"], "context_passage": latest["id"],
            "old_value": str(old_value), "current_value": str(new_value), "observed_value": str(old_value)}


def diagnose(run: dict, catalog: list[dict]) -> dict:
    question = run["question"]
    eligible = [p for p in catalog if p["doc_id"] == question["doc_id"]
                and p["snapshot_date"] <= question["as_of"]]
    if not eligible:
        return {"cause": "insufficient_evidence", "evidence": []}
    latest = max(eligible, key=lambda p: p["snapshot_date"])
    missing = [field for field in ("index_version", "index_passage_ids", "candidates", "context")
               if run.get(field) is None]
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
                "missing_fields": missing, "evidence": evidence}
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
    return {"cause": cause, "expected_passage": latest["id"], "evidence": evidence,
            "limitation": "Document-scoped version chain and single numeric replacements"}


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
