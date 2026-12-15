"""Evidence-backed, question-driven fact graphs for short RAG answers."""

from __future__ import annotations

import re
import unicodedata
from rag_diag.diagnosis.evidence import attributed_span, ENTITY_ALIASES
from rag_diag.diagnosis.fields import field_span, currency_codes

VALUE = re.compile(r"(?<![\w.])(?:[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:st|nd|rd|th)?%?)(?!\w|\.\d)", re.I)
QUALIFIER = re.compile(r"\b(at least|at most|more than|less than|over|under|between|about|around|approximately)\b", re.I)
CITATION = re.compile(r"\[([^\[\]]+)\]")
SNAPSHOT = re.compile(r"\bSnapshot:\s*(\d{4}-\d{2}-\d{2})\b\.?", re.I)
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
ENTITY = re.compile(r"\b(?:[A-Z][\w'’-]*|[A-Z]{2,})(?:\s+(?:[A-Z][\w'’-]*|[A-Z]{2,})){0,4}\b")
STOPWORDS = {"a", "an", "and", "are", "as", "at", "by", "for", "from", "has", "have", "in", "is", "it", "of", "on", "or", "that", "the", "their", "this", "to", "was", "were", "which", "with", "who", "what", "where", "when", "how", "many", "much", "does", "did", "do", "be", "been", "located", "known"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return " ".join(text.replace("–", "-").replace("—", "-").split())


def infer_question_schema(question: str) -> dict:
    """Infer only fields needed for this question and keep relations open."""
    q = normalize(question).rstrip("?？")
    kind = "unknown"
    if re.match(r"who\b", q): kind = "person_or_organization"
    elif re.match(r"where\b", q): kind = "place"
    elif re.match(r"when\b|(?:in|until) what year\b|what year\b|what season\b", q): kind = "date_or_year"
    elif re.match(r"how many\b|how much\b|what (?:is|was) the (?:number|total|amount)\b", q): kind = "quantity"
    elif re.search(r"which .* lines?\b|what .* lines?\b", q): kind = "multi_value"
    elif re.match(r"how old\b", q): kind = "age"
    elif "birthdate" in q: kind = "date_or_year"
    elif "population" in q: kind = "quantity"
    elif "floor" in q: kind = "location_level"
    relation = "answer_value"
    for token, relation_name in {"floor": "located_at_floor", "located": "located_at", "signed": "signed_by", "served": "served_by", "won": "won_by", "score": "has_score", "population": "has_population", "born": "born_on", "died": "died_on"}.items():
        if token in q:
            relation = relation_name
            break
    subject = None
    for pattern in (r"what floor is (.+?) located(?: at| on)?(?: in .+)?$", r"where is (.+?)(?: located)?(?: in .+)?$", r"which .* lines? serve (.+)$", r"how many (.+?)(?: are| is| were| was)\b", r"what is the (?:population|number|total|amount) of (.+)$", r"who (?:was|is|were|are) (?:the )?.+? of (.+)$"):
        match = re.search(pattern, q)
        if match:
            subject = match.group(1).strip(" .")
            break
    qualifier = QUALIFIER.search(q)
    return {"subject": subject, "relation": relation, "answer_type": kind, "qualifier_required": qualifier.group(1).casefold() if qualifier else None}


def _values(text: str) -> list[str]:
    return [m.group(0) for m in VALUE.finditer(text or "")]


def _entities(text: str, question: dict | None = None) -> list[str]:
    body = SNAPSHOT.sub(" ", CITATION.sub(" ", text or ""))
    found = []
    for match in ENTITY.finditer(body):
        value = match.group(0).strip(" .,:;()")
        if value.casefold() not in STOPWORDS and not re.fullmatch(r"\d+", value): found.append(value)
    for token in re.findall(r"[A-Za-z][A-Za-z'’-]{2,}", body):
        if token.casefold() not in STOPWORDS and token.casefold() not in {x.casefold() for x in found}: found.append(token)
    return list(dict.fromkeys(found))


def _unit(text: str) -> str | None:
    match = re.search(r"\b(?:\d+(?:,\d{3})*(?:\.\d+)?)\s*([%]|pages?|teams?|goals?|days?|years?|states?|units?|minutes?|mins?|hours?|seconds?)\b", text or "", re.I)
    return match.group(1).casefold() if match else None


def _graph_base(question: dict, text: str) -> dict:
    schema = infer_question_schema(question.get("text", ""))
    qualifier = QUALIFIER.search(text or "")
    dates = DATE.findall(text or "")
    return {**schema, "values": _values(text), "entities": _entities(text, question), "qualifier": qualifier.group(1).casefold() if qualifier else None, "unit": _unit(text), "scale": re.findall(r"\b(?:million|billion|thousand)\b", normalize(text)), "time": dates[-1] if dates else None, "negated": bool(re.search(r"\b(?:not|never|no|unknown)\b", re.sub(r"\bNo\.\s*(?=\d)", "rank ", text or "", flags=re.I), re.I))}


def quantity_span(question: dict, text: str) -> str | None:
    """Select a unique quantity attached to the noun asked for, preserving scope.

    This uses words supplied by the question, never a question-ID or gold answer.
    Ambiguous matches deliberately retain the full evidence graph.
    """
    noun = re.match(r"how many\s+(.+?)\s+(?:does|did|do|are|is|were|was|have|has|had|can|will)\b", normalize(question.get("text", "")))
    if not noun:
        return None
    # Counted object is the full noun phrase, not an adjective, model prefix or entity.
    phrase = noun[1]
    head = phrase.split()[-1]
    if not head.endswith("s"):
        return None
    object_pattern = "(?:" + re.escape(phrase) + "|" + re.escape(head) + ")"
    value = r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?"
    scope = r"(?:(?:at least|at most|more than|less than|over|under|between|about|around|approximately)\s+)?"
    pattern = scope + value + r"(?:\s*(?:[-–—]|to|and)\s*" + value + r")?(?:\s+(?:million|billion|thousand))?\s+" + object_pattern + r"\b"
    matches = list(re.finditer(pattern, text, re.I))
    return matches[0].group() if len(matches) == 1 else None


def build_fact_graph(question: dict, passage: dict) -> dict:
    """Build the expected graph from the applicable evidence passage."""
    text = passage.get("text", "")
    schema = infer_question_schema(question.get("text", ""))
    bound = attributed_span(question.get("text", ""), text) if schema["answer_type"] in {"quantity", "age", "date_or_year"} else None
    selected = None if bound else field_span(question.get("text", ""), text)
    span = bound["text"] if bound else selected["text"] if selected else quantity_span(question, text)
    # A typed money question can select one explicit currency value, not ages in its context.
    if not span and re.search(r"\b(?:fee|cost|price)\b", question.get("text", ""), re.I):
        money = list(re.finditer(r"(?:US\$|[$£€₹])\s*\d+(?:,\d{3})*(?:\.\d+)?(?:\s+(?:million|billion|thousand))?", text, re.I))
        if len(money) == 1: span = money[0].group()
    graph = _graph_base(question, span or text)
    if span:
        graph.update(answer_text=span, answer_span={"text": span, "start": text.index(span),
                                                  "end": text.index(span) + len(span)})
    if selected:
        graph["answer_span"] = {k: selected[k] for k in ("text", "start", "end")}
        graph["projection_rule"] = selected["rule"]
    if bound:
        graph["answer_span"] = {k: bound[k] for k in ("text", "start", "end")}
        graph["binding"] = bound["binding"]
        graph["subject"] = bound["binding"]["entity"]
    # Question-supplied numbers identify context (season, rank, age group), not new answers.
    context_values = set(normalize(v) for v in _values(question.get("text", "")))
    if graph["answer_type"] == "quantity":
        context_values.update(normalize(v) for v in re.findall(r"\bAs of (\d{4})\b", text, re.I))
    answer_values = [v for v in graph["values"] if normalize(v) not in context_values]
    if answer_values and len(answer_values) != len(graph["values"]):
        graph["context_values"] = sorted(set(normalize(v) for v in graph["values"]) & context_values)
        graph["values"] = answer_values
        # One remaining explicit quantity after removing question/date context has an auditable span.
        if not span and graph["answer_type"] == "quantity" and len(answer_values) == 1:
            occurrences = [m for m in VALUE.finditer(text) if normalize(m[0]) == normalize(answer_values[0])]
            if len(occurrences) == 1 and not graph.get("qualifier") and not graph.get("negated"):
                m = occurrences[0]
                graph["answer_span"] = {"text": m[0], "start": m.start(), "end": m.end()}
                graph["answer_text"] = m[0]
                graph["projection_rule"] = "unique_quantity_after_context"
    graph.update({"passage_id": passage.get("id"), "doc_id": passage.get("doc_id"),
                  "snapshot_date": passage.get("snapshot_date"), "source": passage.get("id")})
    graph.update(passage.get("fact_graph") or {})
    graph["evidence_text"] = passage.get("text", "")
    return graph


def answer_graph(question: dict, answer: str) -> dict:
    body = SNAPSHOT.sub(" ", CITATION.sub(" ", answer or ""))
    graph = _graph_base(question, body)
    citations = CITATION.findall(answer or "")
    graph.update({"citations": citations, "source": citations[0] if citations else None, "text": body.strip()})
    return graph


def _citation_matches(citation: str, expected: dict) -> bool:
    value = normalize(citation).strip("[] ")
    candidates = {normalize(str(x)) for x in (expected.get("passage_id"), expected.get("source"), expected.get("snapshot_date")) if x}
    candidates.update(normalize(p["id"]) for p in expected.get("evidence_passages", []))
    if expected.get("doc_id") and expected.get("snapshot_date"): candidates.add(normalize(f'{expected["doc_id"]}@{expected["snapshot_date"]}'))
    return value in candidates


def validate_answer_graph(question: dict, expected: dict, answer: str, cited_ids: list[str] | None = None, *, require_citation: bool = True) -> dict:
    """Return ``pass``, ``fail`` or ``review`` with machine-readable evidence."""
    observed = answer_graph(question, answer)
    reasons: list[str] = []
    expected_values = {normalize(v) for v in expected.get("values", [])}
    observed_values = {normalize(v) for v in observed.get("values", [])} - set(expected.get("context_values", []))
    if expected_values:
        if not observed_values: reasons.append("value_not_extractable")
        elif expected_values != observed_values: reasons.append("value_mismatch")
    elif expected.get("answer_type") in {"person_or_organization", "place", "multi_value"}:
        expected_entities = {normalize(v) for v in expected.get("entities", []) if len(normalize(v)) >= 3}
        observed_entities = {normalize(v) for v in observed.get("entities", []) if len(normalize(v)) >= 3}
        if expected_entities and not expected_entities.intersection(observed_entities): reasons.append("entity_mismatch")
        elif not expected_entities or not observed_entities: reasons.append("entity_not_extractable")
    expected_currency = currency_codes(expected.get("answer_text", expected.get("evidence_text", "")))
    observed_currency = currency_codes(observed["text"])
    if expected_currency and observed_currency and expected_currency != observed_currency: reasons.append("currency_mismatch")
    if expected.get("scale", []) != observed.get("scale", []): reasons.append("scale_mismatch")
    if expected.get("qualifier") and expected["qualifier"] != observed.get("qualifier"): reasons.append("qualifier_mismatch")
    if expected.get("unit") and expected["unit"] != observed.get("unit"): reasons.append("unit_mismatch")
    if expected.get("negated") != observed.get("negated") and expected.get("negated") is not None: reasons.append("negation_mismatch")
    citations = list(cited_ids or []) + observed.get("citations", [])
    citation = any(_citation_matches(c, expected) for c in citations)
    citation_issues = []
    if not observed.get("citations"): citation_issues.append("missing_citation")
    elif not citation or any(not _citation_matches(c, expected) for c in observed["citations"]): citation_issues.append("unsupported_citation")
    if require_citation and citation_issues: reasons.append("unsupported_citation")
    binding = expected.get("binding")
    if binding:
        wrong = [e for e in binding["alternatives"] if e != binding["entity"]
                 and re.search(r"(?<!\w)" + re.escape(e.casefold()) + r"(?!\w)", normalize(observed["text"]))]
        wrong += [alias for alias, entity in ENTITY_ALIASES.items()
                  if any(entity == alternative.casefold() for alternative in binding["alternatives"] if alternative != binding["entity"])
                  and re.search(r"\b" + alias + r"\b", normalize(observed["text"]))]
        if wrong: reasons.append("entity_binding_mismatch")
    # Empty, abstained or untyped nonnumeric answers cannot pass on a citation alone.
    if not observed.get("text") or re.match(r"^unknown\b", normalize(observed.get("text", ""))):
        reasons.append("answer_not_extractable")
    if not expected_values and expected.get("answer_type") not in {"person_or_organization", "place", "multi_value"}:
        reasons.append("answer_not_extractable")
    if expected.get("time") and expected["time"] != observed.get("time"):
        reasons.append("time_mismatch")
    if not reasons: status = "pass"
    elif all(reason == "unsupported_citation" for reason in reasons) or any("not_extractable" in reason for reason in reasons): status = "review"
    else: status = "fail"
    return {"status": status, "reasons": reasons, "expected": expected, "observed": observed, "citation_supported": citation,
            "citation_check": {"status": "pass" if not citation_issues else "review", "reasons": citation_issues},
            "require_citation": require_citation}
