"""Small, inspectable fact graphs for versioned short-answer RAG checks."""

from __future__ import annotations

import re
import unicodedata

VALUE = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?%?(?!\w|\.\d)", re.I)
QUALIFIER = re.compile(r"\b(at least|at most|more than|less than|over|under|between)\b", re.I)
CITATION = re.compile(r"\[[^\[\]]+\]")
SNAPSHOT = re.compile(r"\bSnapshot:\s*\d{4}-\d{2}-\d{2}\b\.?", re.I)


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.replace("–", "-").replace("—", "-").split())


def _subject(question: str) -> str | None:
    q = _clean(question).rstrip("?")
    patterns = (
        r"what floor is (.+?) located(?: at| on)?(?: in .+)?$",
        r"where is (.+?)(?: located)?(?: in .+)?$",
        r"which tram lines serve (.+)$",
        r"how many (.+?)(?: are| is| were| was)\b",
        r"what is the (?:population|number|total) of (.+)$",
        r"(.+?) (?:is|was) located (?:at|on)\b",
    )
    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            return match.group(1).strip(" .")
    return None


def _relation(question: str) -> str:
    q = _clean(question)
    if "floor" in q:
        return "located_at_floor"
    if "when" in q or "what year" in q or "what season" in q:
        return "has_time_value"
    if "which lines" in q or "what tram lines" in q:
        return "served_by_lines"
    if "percent" in q or "%" in q or "ratio" in q:
        return "has_percentage_or_ratio"
    if any(word in q for word in ("how many", "how much", "what is the number")):
        return "has_quantity"
    return "has_answer_value"


def _values(text: str) -> list[str]:
    return [m.group(0) for m in VALUE.finditer(text)]


def build_fact_graph(question: dict, passage: dict) -> dict:
    """Build one graph from a question and its supporting passage."""
    text = passage.get("text", "")
    return {
        "subject": _subject(question.get("text", "")),
        "relation": _relation(question.get("text", "")),
        "values": _values(text),
        "qualifier": (QUALIFIER.search(text) or QUALIFIER.search(question.get("text", ""))).group(1).casefold()
        if (QUALIFIER.search(text) or QUALIFIER.search(question.get("text", ""))) else None,
        "passage_id": passage.get("id"),
        "snapshot_date": passage.get("snapshot_date"),
    }


def answer_graph(question: dict, answer: str) -> dict:
    """Extract the same fields from a generated answer."""
    body = SNAPSHOT.sub(" ", CITATION.sub(" ", answer or ""))
    return {"subject": _subject(body), "relation": _relation(question.get("text", "")),
            "values": _values(body),
            "qualifier": (QUALIFIER.search(body).group(1).casefold() if QUALIFIER.search(body) else None),
            "negated": bool(re.search(r"\b(?:not|never|no)\b", body, re.I))}


def validate_answer_graph(question: dict, expected: dict, answer: str, cited_ids: list[str]) -> dict:
    """Compare answer facts to the expected graph and return reasons for review."""
    observed = answer_graph(question, answer)
    expected_values = {_clean(value) for value in expected["values"]}
    observed_values = {_clean(value) for value in observed["values"]}
    reasons = []
    if not expected_values.intersection(observed_values):
        reasons.append("value_mismatch")
    if expected.get("qualifier") and expected["qualifier"] != observed.get("qualifier"):
        reasons.append("qualifier_mismatch")
    if observed.get("negated"):
        reasons.append("negation_mismatch")
    expected_subject = expected.get("subject")
    observed_subject = observed.get("subject")
    if expected_subject and observed_subject and expected_subject != observed_subject:
        reasons.append("subject_mismatch")
    if expected.get("passage_id") not in cited_ids:
        reasons.append("unsupported_citation")
    return {"valid": not reasons, "reasons": reasons, "expected": expected, "observed": observed}
