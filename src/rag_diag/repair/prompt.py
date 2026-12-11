"""Prompt construction for minimal, evidence-directed answer repair."""

from __future__ import annotations

import json


DEFAULT_CITATION_FORMATS = ("[2024-09-01]", "[doc_id@date]", "[full passage ID]")


def build_repair_prompt(
    question: dict,
    expected_fact_graph: dict,
    failure_reason: str | list[str],
    citation_formats: list[str] | tuple[str, ...] | None = None,
    context: list[dict] | None = None,
) -> list[dict]:
    """Build an open-field repair prompt from recorded evidence.

    The graph is serialized as data so question schemas remain open and the model
    is not forced into a fixed question template.
    """
    reasons = [failure_reason] if isinstance(failure_reason, str) else list(failure_reason)
    formats = list(citation_formats or DEFAULT_CITATION_FORMATS)
    material = []
    for passage in context or []:
        material.append({
            "id": passage.get("id"),
            "doc_id": passage.get("doc_id"),
            "snapshot_date": passage.get("snapshot_date"),
            "title": passage.get("title"),
            "text": passage.get("text", ""),
        })
    payload = {
        "question": question,
        "expected_fact_graph": expected_fact_graph,
        "failure_reason": reasons,
        "available_citation_formats": formats,
        "evidence": material,
    }
    instruction = (
        "Repair the answer using only the supplied evidence and expected fact graph. "
        "Return one brief direct answer and a supporting citation. Preserve every "
        "required scope word (such as at least, at most, more than, less than, over, "
        "under, or between), the entity answer, negation, units, and time information. "
        "Do not add outside facts, repeat retrieval, or discuss the repair. A citation "
        "may use [2024-09-01], [doc_id@date], or the complete passage ID exactly. "
        "If the graph cannot be supported by the evidence, answer Unknown.\n\n"
        "Repair input (JSON):\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": question.get("text", "")},
    ]
