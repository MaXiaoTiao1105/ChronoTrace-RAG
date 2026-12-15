import json

import pytest

from rag_diag.cli import main
from rag_diag.diagnosis.impact import document_impact
from rag_diag.diagnosis.incidents import consolidate_incidents
from rag_diag.diagnosis.root_cause import diagnose
from rag_diag.repair.runtime import repair_run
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


@pytest.fixture
def nonnumeric_conflict():
    latest = {**NEW, "text": "Open on Friday."}
    run = {**CURRENT, "context": [latest], "answer": "Monday [b]"}
    check = {"version": "question-support-v2", "status": "fail", "reasons": ["claim_not_supported"],
             "claims": ["Open on Monday."], "support_scores": [0.01], "evidence_passage_id": "b",
             "support_input": latest["text"]}
    return run, latest, check


def test_minicheck_requires_grounded_verified_failure(nonnumeric_conflict):
    run, latest, check = nonnumeric_conflict
    for result in (None, {**check, "status": "review"}, {**check, "support_scores": [0.6]},
                   {**check, "evidence_passage_id": "a"}):
        diagnosis = diagnose(run, [latest], semantic_result=result)
        assert diagnosis["cause"] == "no_version_fault_detected"
        assert diagnosis["used_semantic_verification"] is False
    structural = diagnose(RUN, [latest], semantic_result=check)
    assert structural["cause"] == "stale_index"
    assert structural["used_semantic_verification"] is False

    numeric_check = {**check, "claims": ["Limit 10."], "support_input": NEW["text"]}
    numeric = diagnose({**CURRENT, "answer": "10 [b]"}, [OLD, NEW], semantic_result=numeric_check)
    assert "numeric_version_conflict" in numeric["evidence"][-1]
    assert numeric["used_semantic_verification"] is False
    diagnosis = diagnose(run, [latest], semantic_result=check)
    assert diagnosis["cause"] == "generation_conflict"
    assert diagnosis["evidence"][-1]["semantic_conflict"] == check
    assert diagnosis["used_semantic_verification"] is True


@pytest.mark.parametrize("run,catalog", [
    ({}, []),
    (RUN, []),
    ({**RUN, "candidates": [{}]}, [OLD, NEW]),
    ({**RUN, "context": None}, [OLD, NEW]),
])
def test_insufficient_diagnosis_has_semantic_flag(run, catalog):
    diagnosis = diagnose(run, catalog)
    assert diagnosis["cause"] == "insufficient_evidence"
    assert diagnosis["used_semantic_verification"] is False


def test_repair_input_reuses_recorded_minicheck_diagnosis(db, nonnumeric_conflict):
    run, latest, check = nonnumeric_conflict
    db.put("semantic", "run", run)
    db.put("verification-semantic", "answer_verification", check, "semantic")
    catalog = [{**OLD, "text": "Open on Monday."}, latest]
    db.put("diagnosis-semantic", "diagnosis", diagnose(run, catalog, semantic_result=check), "semantic")

    class Generator:
        def generate_messages(self, messages, context):
            return {"answer": "Friday [b]"}

    repair_run(db, "semantic", catalog, Generator())

    diagnosis = db.get("repair-input-semantic")["diagnosis"]
    assert diagnosis == db.get("diagnosis-semantic")
    assert diagnosis["cause"] == "generation_conflict"
    assert diagnosis["used_semantic_verification"] is True
