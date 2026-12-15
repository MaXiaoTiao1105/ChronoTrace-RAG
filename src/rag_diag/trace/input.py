"""Minimal recorded RAG input, independent of a dataset or version catalog."""
from __future__ import annotations

import hashlib
import json

SCHEMA_VERSION = "rag-record-v1"


def normalize_record(record: dict) -> dict:
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Expected schema_version=rag-record-v1")
    forbidden = {"reference", "gold_answer", "supporting_facts", "label", "expected_answer"}
    if forbidden.intersection(record) or forbidden.intersection(record.get("question", {})):
        raise ValueError("Evaluation labels must be stored separately")
    question = record.get("question", {})
    if not isinstance(question.get("text"), str) or not question["text"].strip():
        raise ValueError("A nonempty question text is required")
    if not isinstance(question.get("id"), str) or not question["id"]:
        raise ValueError("A question ID is required")
    if not isinstance(record.get("answer"), str):
        raise ValueError("The original answer must be a string")
    known = {}
    for field in ("candidates", "context"):
        passages = record.get(field)
        if not isinstance(passages, list):
            raise ValueError(f"{field} must be a list of recorded passages")
        ids = []
        for p in passages:
            if not isinstance(p, dict) or not isinstance(p.get("id"), str) or not p["id"] or not isinstance(p.get("text"), str):
                raise ValueError("Passages require an ID and exact text")
            if forbidden.intersection(p):
                raise ValueError("Supporting annotations must not enter recorded evidence")
            if "title" in p and not isinstance(p["title"], str):
                raise ValueError("Passage titles must be strings when supplied")
            ids.append(p["id"])
            if p["id"] in known and known[p["id"]] != p["text"]:
                raise ValueError("One passage ID cannot identify different evidence")
            known[p["id"]] = p["text"]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate passage IDs in {field}")
    return dict(record)


def context_bundle(context: list[dict]) -> dict:
    """Group the supplied context for joint checking; retain every source passage.

    The content hash is an internal bundle identifier, never a document version,
    retrieved evidence ID or annotated supporting passage.
    """
    sources = [{k:p.get(k) for k in ("id", "title", "text")} for p in context]
    digest = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    return {"id": "context-bundle:"+digest, "title": "",
            "text": "\n\n".join((p.get("title", "")+"\n"+p["text"]).strip() for p in context),
            "evidence_passages": sources}


def supporting_context(context: list[dict], expected: dict) -> list[dict]:
    sources = expected.get("evidence_passages")
    if sources is not None:
        if not sources:
            return []
        selected = []
        for source in sources:
            match = next((p for p in context if p.get("id") == source["id"]
                          and p.get("text") == source["text"]
                          and p.get("title") == source.get("title")), None)
            if match is None:
                return []
            selected.append(match)
        bundle = context_bundle(selected)
        return [bundle] if bundle["text"] == expected.get("evidence_text") and bundle["id"] == expected.get("passage_id") else []
    return [p for p in context if p.get("id") == expected.get("passage_id")
            and p.get("text") == expected.get("evidence_text")]
