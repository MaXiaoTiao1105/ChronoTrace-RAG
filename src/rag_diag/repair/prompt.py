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
    previous_answer: str = "",
) -> list[dict]:
    """Build an open-field repair prompt from recorded evidence.

    The graph is serialized as data so question schemas remain open and the model
    is not forced into a fixed question template.
    """
    reasons = [failure_reason] if isinstance(failure_reason, str) else list(failure_reason)
    concrete = [f'[{expected_fact_graph[k]}]' for k in ("snapshot_date", "passage_id") if expected_fact_graph.get(k)]
    formats = list(citation_formats or concrete or DEFAULT_CITATION_FORMATS)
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
        "question": {k: question[k] for k in ("text", "as_of", "doc_id") if k in question},
        "previous_answer": previous_answer,
        "expected_fact_graph": expected_fact_graph,
        "failure_reason": reasons,
        "available_citation_formats": formats,
        "evidence": material,
    }
    instruction = (
        "In this archive, facts persist until superseded. Use the latest supplied snapshot "
        "at or before the question date, including a snapshot earlier than that date. "
        "Repair the answer using only the supplied evidence and expected fact graph. "
        "Return one brief direct answer. A visible citation is optional; provenance is recorded internally. Preserve every "
        "required scope word (such as at least, at most, more than, less than, over, "
        "under, or between), the entity answer, negation, units, and time information. "
        "Copy required graph values and their qualifiers exactly, including required time fields. "
        "Change only the fields named in failure_reason; preserve already supported facts. "
        "Do not add outside facts, repeat retrieval, or discuss the repair. If citing, "
        "copy one of available_citation_formats exactly; never copy a placeholder. "
        "If the graph cannot be supported by the evidence, answer Unknown.\n\n"
        "Repair input (JSON):\n" + json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": question.get("text", "")},
    ]
