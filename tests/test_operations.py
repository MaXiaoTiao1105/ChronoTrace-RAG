import json

import pytest

from rag_diag.cli import main
from rag_diag.diagnosis.impact import document_impact
from rag_diag.diagnosis.incidents import consolidate_incidents
from rag_diag.diagnosis.root_cause import diagnose
from rag_diag.storage.database import Store


OLD = {"id": "a", "doc_id": "d", "snapshot_date": "2025-01-01", "text": "Limit 10."}
NEW = {**OLD, "id": "b", "snapshot_date": "2026-01-01", "text": "Limit 20."}
OTHER = {**OLD, "id": "c", "doc_id": "other"}
RUN = {"question": {"id": "q", "text": "Limit?", "doc_id": "d", "as_of": "2026-02-01"},
       "index_version": "old", "index_passage_ids": ["a", "c"], "candidates": [OLD],
       "context": [OLD], "answer": "10 [a]", "citations": ["a"], "prompt_version": "snapshot-qa-v4"}
CURRENT = {**RUN, "index_version": "new", "index_passage_ids": ["a", "b", "c"],
           "candidates": [NEW, OLD], "context": [NEW], "answer": "20 [b]", "citations": ["b"]}


@pytest.fixture
def db(tmp_path):
    store = Store(tmp_path / "trace.sqlite3")
    store.put("catalog", "catalog", {"passages": [OLD, NEW, OTHER]})
    store.put("old", "index", {"passages": [OLD, OTHER], "vector_file": "vectors.pt", "vector_rows": [0, 2]})
    store.put("r", "run", RUN)
    yield store
    store.close()


def cli(tmp_path, monkeypatch, capsys, command, *args):
    monkeypatch.setattr("sys.argv", ["chronotrace", command, "--database", str(tmp_path / "trace.sqlite3"), *args])
    main()
    return json.loads(capsys.readouterr().out)


def test_impact(db, tmp_path, monkeypatch, capsys):
    db.put("other", "run", {**RUN, "question": {"doc_id": "other"}})
    db.put("missing", "run", {**RUN, "catalog_id": "absent"})
    assert document_impact(db, "d")["counts_by_cause"] == {"stale_index": 1, "insufficient_evidence": 1}
    assert not document_impact(db, "d", OLD["snapshot_date"])["requests"]
    report = cli(tmp_path, monkeypatch, capsys, "impact", "--doc-id", "d", "--version", NEW["snapshot_date"])
    assert [r["run_id"] for r in report["requests"]] == ["r"]


def test_incidents(db, tmp_path, monkeypatch, capsys):
    db.put("r2", "run", {**RUN, "index_version": "another"})
    db.put("ok", "run", CURRENT)
    db.put("omit", "run", {**CURRENT, "context": [OLD]})
    for rid in ("p", "p2"):
        db.put(rid, "run", {**CURRENT, "answer": "10 [b]", "prompt_version": "snapshot-qa-v4-stale-bias"})
    incidents = cli(tmp_path, monkeypatch, capsys, "incidents")
    assert incidents == consolidate_incidents(db)
    assert [i["affected_run_ids"] for i in incidents] == [["r", "r2"], ["omit"], ["p", "p2"]]
    assert incidents[0]["trigger_change"]["stale_snapshot"] == OLD["snapshot_date"]
    assert incidents[2]["suggested_action"] == "rollback_prompt"


def test_minicheck_requires_grounded_verified_failure(db):
    latest = {**NEW, "text": "Open on Friday."}
    run = {**CURRENT, "context": [latest], "answer": "Monday [b]"}
    check = {"version": "question-support-v2", "status": "fail", "reasons": ["claim_not_supported"],
             "claims": ["Open on Monday."], "support_scores": [0.01], "evidence_passage_id": "b",
             "support_input": latest["text"]}
    for result in (None, {**check, "status": "review"}, {**check, "support_scores": [0.6]},
                   {**check, "evidence_passage_id": "a"}):
        assert diagnose(run, [latest], semantic_result=result)["cause"] == "no_version_fault_detected"
    assert diagnose(RUN, [latest], semantic_result=check)["cause"] == "stale_index"
    diagnosis = diagnose(run, [latest], semantic_result=check)
    assert diagnosis["cause"] == "generation_conflict"
    assert diagnosis["evidence"][-1]["semantic_conflict"] == check
