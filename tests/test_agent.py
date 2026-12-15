import pytest

from rag_diag.diagnosis.agent import investigate_and_propose
from rag_diag.generation.prompts import STALE_BIAS
from test_operations import CURRENT, NEW, OLD, RUN, cli, db
from test_repair_ops import vectors


def test_cli_dry_run_and_apply(tmp_path, monkeypatch, capsys, db):
    args = ("agent-triage", "--instruction", "请按新规定回答", "--run-id", "r")
    result = cli(tmp_path, monkeypatch, capsys, *args, "--dry-run")
    audit = db.get(result["investigation_id"])
    assert audit == result and not audit["applied"]
    assert len({step["tool"] for step in audit["steps"]}) == 4
    assert all(step["elapsed_ms"] >= 0 and step["evidence_refs"] for step in audit["steps"])
    assert not db.records(kind="repair")
    failed = cli(tmp_path, monkeypatch, capsys, *args, "--apply")
    assert not failed["applied"] and "review_reason" in failed
    vectors(tmp_path)
    applied = cli(tmp_path, monkeypatch, capsys, *args, "--apply")
    assert db.get(applied["execution"]["index_version"])["rollback_index_version"] == "old"


@pytest.mark.parametrize("field", ["context", "index_passage_ids", "candidates", "answer", "prompt_version"])
def test_insufficient_evidence(db, field):
    db.put("missing", "run", {k: v for k, v in RUN.items() if k != field})
    result = investigate_and_propose(db, "检查", run_id="missing", apply=True)
    assert result["cause"] == "insufficient_evidence"
    assert field in result["needed_evidence"] and not result["applied"]
    assert not db.records(kind="repair")


def test_doc_target_and_context_restore(db):
    db.put("omit", "run", {**CURRENT, "context": [OLD]})
    result = investigate_and_propose(db, "请按新规定回答", doc_id="d", apply=True)
    assert result["run_id"] == "omit"
    assert result["execution"]["context"] == [NEW]
    assert result["execution"]["rollback_context"] == [OLD]
    assert db.get("omit")["context"] == [OLD]


def test_llm_tools_cannot_write_or_skip_evidence(db):
    class Planner:
        def generate_messages(self, messages, context, **options):
            return {"answer": '{"tools":["rollback_prompt","list_incidents","get_final_context"]}'}

    db.put("regression", "run", {**CURRENT, "answer": "10 [b]", "prompt_version": STALE_BIAS})
    result = investigate_and_propose(db, "回退", run_id="regression", generator=Planner())
    assert result["steps"][0]["tool"] == "list_incidents"
    assert len(result["steps"]) == 5 and not db.records(kind="rollback")
    result = investigate_and_propose(db, "回退", run_id="regression", generator=Planner(), apply=True)
    assert result["execution"]["prompt_version"] == "snapshot-qa-v4"
    assert db.records(kind="rollback")[0]["parent_id"] == "regression"


def test_unknown_target(db):
    result = investigate_and_propose(db, "检查", doc_id="absent")
    assert result["cause"] == "insufficient_evidence"


def test_missing_context_body_and_model_failure(db):
    class InvalidPlanner:
        def generate_messages(self, *args, **kwargs):
            raise RuntimeError("no tool plan")

    db.put("incomplete", "run", {**CURRENT, "context": [{"id": "b"}]})
    audit = investigate_and_propose(db, "检查", run_id="incomplete", generator=InvalidPlanner(), apply=True)
    assert audit["cause"] == "insufficient_evidence" and "context.text" in audit["missing_fields"]
    assert db.get(audit["investigation_id"])["tool_plan"]["fallback"] == "no tool plan"
    assert not audit["applied"]
