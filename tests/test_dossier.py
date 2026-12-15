from rag_diag.diagnosis.dossier import build_dossier
from test_operations import CURRENT, RUN, cli, db


def test_document_dossier(db, tmp_path, monkeypatch, capsys):
    db.put("fix", "repair", {"action": "partial_rebuild_index", "rollback_index_version": "old"}, "r")
    db.put("retest", "run", CURRENT, "fix")
    db.put("undo", "rollback", {"action": "rollback_index"}, "fix")
    db.put("rollback-run", "run", {**RUN, "replay_stage": "rollback"}, "undo")
    for stage in ("control_before", "control_after"):
        db.put(stage, "run", {**RUN, "question": {**RUN["question"], "id": "stable", "doc_id": "other"},
                              "replay_stage": stage}, "fix")
    report = cli(tmp_path, monkeypatch, capsys, "dossier", "--doc-id", "d")
    assert db.get(report["dossier_id"]) == report
    assert "-Limit 10." in report["changes"][0]["diff"] and "+Limit 20." in report["changes"][0]["diff"]
    assert report["affected_questions"][0]["question_id"] == "q"
    assert report["incidents"][0]["affected_run_ids"] == ["r", "rollback-run"]
    assert [r["id"] for r in report["actions"]] == ["fix", "undo"]
    comparison = report["comparisons"]
    assert comparison["affected"][0]["before"]["answer"] == "10 [a]"
    assert [a["answer"] for a in comparison["affected"][0]["after"]] == ["20 [b]"]
    assert comparison["stable_controls"][0]["answer_changed"] is False


def test_no_synthetic_outcomes(db):
    assert build_dossier(db, "d")["comparisons"]["affected"][0]["after"] == []
    assert not build_dossier(db, "absent")["actions"]
