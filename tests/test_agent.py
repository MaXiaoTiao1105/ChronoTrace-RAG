import pytest

from rag_diag.diagnosis import agent

from rag_diag.diagnosis.agent import investigate_and_propose
from rag_diag.generation.prompts import STALE_BIAS
from test_operations import CURRENT, NEW, OLD, RUN, cli, db


def test_cli_dry_run(tmp_path, monkeypatch, capsys, db):
    args = ("agent-triage", "--instruction", "请按新规定回答", "--run-id", "r")
    result = cli(tmp_path, monkeypatch, capsys, *args, "--dry-run")
    audit = db.get(result["investigation_id"])
    assert audit == result and not audit["applied"]
    assert len({step["tool"] for step in audit["steps"]}) == 5
    assert all(step["elapsed_ms"] >= 0 and step["evidence_refs"] for step in audit["steps"])
    assert not db.records(kind="repair")


def test_cli_apply_with_archive(tmp_path, monkeypatch, capsys, db):
    from test_repair_ops import vectors

    args = ("agent-triage", "--instruction", "请按新规定回答", "--run-id", "r")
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
            return {"answer": '{"tools":["rollback_prompt","list_incidents","list_incidents","get_final_context"]}'}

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
    assert result["related_incidents"] == []


def test_missing_context_body_and_model_failure(db):
    class InvalidPlanner:
        def generate_messages(self, *args, **kwargs):
            raise RuntimeError("no tool plan")

    db.put("incomplete", "run", {**CURRENT, "context": [{"id": "b"}]})
    audit = investigate_and_propose(db, "检查", run_id="incomplete", generator=InvalidPlanner(), apply=True)
    assert audit["cause"] == "insufficient_evidence" and "context.text" in audit["missing_fields"]
    assert db.get(audit["investigation_id"])["tool_plan"]["fallback"] == "no tool plan"
    assert not audit["applied"]


@pytest.mark.parametrize("target", [{"run_id": "r"}, {"doc_id": "d"}])
@pytest.mark.parametrize("mode", ["offline", "llm"])
def test_agent_audits_related_incidents(db, monkeypatch, target, mode):
    class Planner:
        def generate_messages(self, messages, context, **options):
            return {"answer": '{"tools":["get_final_context"]}'}

    db.put("other", "run", {**RUN, "question": {**RUN["question"], "doc_id": "other"},
                            "index_passage_ids": [], "candidates": [], "context": []})
    db.put("regression", "run", {**CURRENT, "answer": "10 [b]", "prompt_version": STALE_BIAS})
    db.put("r2", "run", RUN)

    calls = []
    consolidate = agent.consolidate_incidents

    def count_calls(store):
        calls.append(store)
        return consolidate(store)

    monkeypatch.setattr(agent, "consolidate_incidents", count_calls)
    result = investigate_and_propose(db, "请按新规定回答", generator=Planner() if mode == "llm" else None,
                                     **target)
    [record] = db.records(kind="agent_investigation")
    audit = record["payload"]
    assert audit == result and audit["mode"] == mode
    assert calls == [db]
    stages = {tool.__name__ for tool in agent.STAGES}
    assert len({step["tool"] for step in audit["steps"]
                if step["tool"] in stages and step["output"] and step["evidence_refs"]}) >= 2
    [incident_step] = [step for step in audit["steps"] if step["tool"] == "list_incidents"]
    related = audit["related_incidents"]
    assert len(related) == (2 if "doc_id" in target else 1)
    assert related[0] == {
        "incident_id": incident_step["output"][0]["incident_id"],
        "affected_run_ids": ["r", "r2"],
        "trigger_change": {"doc_id": "d", "latest_snapshot": NEW["snapshot_date"],
                           "stale_snapshot": OLD["snapshot_date"]},
        "suggested_action": "partial_rebuild_index",
    }
    if "doc_id" in target:
        assert related[1]["affected_run_ids"] == ["regression"]
        assert related[1]["trigger_change"] == {"prompt_version": STALE_BIAS}
