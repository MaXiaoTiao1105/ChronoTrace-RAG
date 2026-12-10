"""Evidence-backed, open-schema fact graphs for short-answer RAG checks."""

from __future__ import annotations

import re
import unicodedata

VALUE = re.compile(r"(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?%?(?!\w|\.\d)", re.I)
QUALIFIER = re.compile(r"\b(at least|at most|more than|less than|over|under|between)\b", re.I)
CITATION = re.compile(r"\[[^\[\]]+\]")
SNAPSHOT = re.compile(r"\bSnapshot:\s*\d{4}-\d{2}-\d{2}\b\.?", re.I)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").casefold()
    return " ".join(text.replace("–", "-").replace("—", "-").split())


def infer_question_schema(question: str) -> dict:
    """Infer only the fields needed for this question, leaving relations open."""
    q = normalize(question).rstrip("?？")
    kind = "unknown"
    if re.match(r"who\b", q):
        kind = "person_or_organization"
    elif re.match(r"where\b", q):
        kind = "place"
    elif re.match(r"when\b|what year\b|what season\b", q):
        kind = "date_or_year"
    elif re.match(r"how many\b|how much\b|what (?:is|was) the (?:number|total|amount)\b", q):
        kind = "quantity"
    elif re.search(r"which .* lines?\b|what .* lines?\b", q):
        kind = "multi_value"
    elif "floor" in q:
        kind = "location_level"
    relation = "answer_value"
    relation_patterns = {
        "floor": "located_at_floor", "located": "located_at", "signed": "signed_by",
        "served": "served_by", "won": "won_by", "score": "has_score",
        "population": "has_population", "born": "born_on", "died": "died_on",
    }
    for token, relation_name in relation_patterns.items():
        if token in q:
            relation = relation_name
            break
    subject = None
    patterns = (
        r"what floor is (.+?) located(?: at| on)?(?: in .+)?$",
        r"where is (.+?)(?: located)?(?: in .+)?$",
        r"which .* lines? serve (.+)$",
        r"how many (.+?)(?: are| is| were| was)\b",
        r"what is the (?:population|number|total|amount) of (.+)$",
    )
    for pattern in patterns:
        match = re.search(pattern, q)
        if match:
            subject = match.group(1).strip(" .")
            break
    return {"subject": subject, "relation": relation, "answer_type": kind,
            "qualifier_required": (QUALIFIER.search(q).group(1).casefold()
                                    if QUALIFIER.search(q) else None)}


def _values(text: str) -> list[str]:
    return [m.group(0) for m in VALUE.finditer(text)]


def build_fact_graph(question: dict, passage: dict) -> dict:
    schema = infer_question_schema(question.get("text", ""))
    text = passage.get("text", "")
    qualifier = QUALIFIER.search(text)
    return {**schema, "values": _values(text),
            "qualifier": qualifier.group(1).casefold() if qualifier else None,
            "passage_id": passage.get("id"), "snapshot_date": passage.get("snapshot_date"),
            "evidence_text": text}


def answer_graph(question: dict, answer: str) -> dict:
    body = SNAPSHOT.sub(" ", CITATION.sub(" ", answer or ""))
    schema = infer_question_schema(question.get("text", ""))
    return {**schema, "values": _values(body),
            "qualifier": (QUALIFIER.search(body).group(1).casefold()
                           if QUALIFIER.search(body) else None),
            "negated": bool(re.search(r"\b(?:not|never|no|unknown)\b", body, re.I)),
            "text": body.strip()}


def validate_answer_graph(question: dict, expected: dict, answer: str, cited_ids: list[str]) -> dict:
    """Return pass, fail, or review without pretending uncertain extraction is failure."""
    observed = answer_graph(question, answer)
    reasons = []
    expected_values = {normalize(v) for v in expected.get("values", [])}
    observed_values = {normalize(v) for v in observed.get("values", [])}
    if not observed_values or not expected_values:
        reasons.append("value_not_extractable")
    elif not expected_values.intersection(observed_values):
        reasons.append("value_mismatch")
    if expected.get("qualifier") and expected["qualifier"] != observed.get("qualifier"):
        reasons.append("qualifier_mismatch")
    if observed.get("negated"):
        reasons.append("negation_mismatch")
    citation = expected.get("passage_id") in cited_ids
    if not citation:
        reasons.append("unsupported_citation")
    if reasons and all(reason == "unsupported_citation" for reason in reasons):
        status = "review"
    elif reasons:
        status = "fail"
    else:
        status = "pass"
    return {"status": status, "reasons": reasons, "expected": expected, "observed": observed,
            "citation_supported": citation}
