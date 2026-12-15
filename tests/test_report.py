import base64
import hashlib
import json
from html.parser import HTMLParser

from rag_diag.report.html import write_report
from rag_diag.storage.database import Store


class ReportDocument(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.sections = []
        self.scripts = {}
        self.active = None
        self.external_resources = []
        self.policy = ""
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "section":
            self.sections.append(attrs["id"])
        if tag == "script":
            self.active = attrs.get("id", "script")
            self.scripts[self.active] = ""
        if tag == "meta" and attrs.get("http-equiv") == "Content-Security-Policy":
            self.policy = attrs["content"]
        if "src" in attrs or (tag == "link" and "href" in attrs):
            self.external_resources.append(attrs)

    def handle_endtag(self, tag):
        if tag == "script":
            self.active = None

    def handle_data(self, text):
        if self.active:
            self.scripts[self.active] += text

    def data(self):
        data = json.loads(self.scripts["report-data"])
        for field, entries in data["shared"].items():
            for run in data["runs"]:
                if field in run:
                    run[field] = entries[run[field]]
        return data


QUESTION = {"id": "q1", "doc_id": "article", "as_of": "2025-06-01", "text": "限额是多少？"}
OLD = {"id": "article@old", "doc_id": "article", "snapshot_date": "2025-01-01", "text": "限额为 2"}
NEW = {"id": "article@new", "doc_id": "article", "snapshot_date": "2025-06-01", "text": "限额为 3"}


def _save_run(store, name, context, members, *, parent=None, stage=None, cause=None, **overrides):
    run = {"question": QUESTION, "index_version": "snapshot", "index_passage_ids": members,
           "answer": context["text"], "citations": [context["id"]], "candidates": [context], "context": [context]}
    store.put(name, "run", {**run, "replay_stage": stage or name, **overrides}, parent)
    if cause:
        store.put(name + "-diagnosis", "diagnosis", {"cause": cause, "expected_passage": NEW["id"]}, name)


def test_walkthrough_groups_six_steps_by_linked_evidence(tmp_path):
    trace = tmp_path / "trace.sqlite3"
    store = Store(trace)
    both = [OLD["id"], NEW["id"]]
    try:
        # The optional dossier is the only source of the older revision.
        store.put("catalog", "catalog", {"passages": [NEW]})
        store.put("snapshot", "index", {"rollback_index_version": "prior-snapshot", "vectors_sha256": "abc"})
        _save_run(store, "index_fault", OLD, [OLD["id"], "irrelevant@date"], cause="stale_index")
        _save_run(store, "context_fault", OLD, both, cause="context_omission", candidates=[OLD, NEW])
        _save_run(store, "generation_fault", NEW, both, cause="generation_conflict", answer="2")
        _save_run(store, "index_fix_index_fault", NEW, both, parent="action")
        _save_run(store, "index_fix_context_fault", OLD, both, parent="context_fault")
        _save_run(store, "manual_context_index_fault", NEW, [OLD["id"]], parent="index_fault")
        _save_run(store, "manual_context_context_fault", NEW, both, parent="context_fault")
        _save_run(store, "generation_replay", NEW, both, parent="generation_fault")
        _save_run(store, "control_before", OLD, both, parent="action", question=QUESTION | {"id": "stable"})
        _save_run(store, "control_after", OLD, both, parent="action", question=QUESTION | {"id": "stable"})
        _save_run(store, "rollback", OLD, [OLD["id"]], parent="undo", cause="stale_index")
        store.put("action", "repair", {"action": "partial_rebuild_index", "rollback_index_version": "snapshot"}, "index_fault")
        store.put("undo", "rollback", {"action": "rollback_index", "index_version": "snapshot"}, "action")
        store.put("acceptance", "repair_acceptance", {"answer": "3", "final_status": "pass"}, "index_fault")
        store.put("check", "answer_verification", {"claims": ["限额为 2"], "support_scores": [0.2],
                                                 "audit_calls": [{"prompt": "hidden prompt"}]}, "generation_fault")
    finally:
        store.close()
    dossier, triage = tmp_path / "dossiers", tmp_path / "triage"
    dossier.mkdir()
    triage.mkdir()
    (dossier / "case.json").write_text(json.dumps({"dossier_id": "archive", "doc_id": "article",
                                                  "changes": [{"before": OLD, "after": NEW}]}))
    (triage / "case.json").write_text(json.dumps({"apply": {
        "investigation_id": "inspection", "doc_id": "article", "run_id": "index_fault", "applied": True,
        "steps": [{"tool": "get_index_snapshot", "elapsed_ms": 1.25, "input": {"run_id": "index_fault"},
                   "evidence_refs": ["snapshot"], "output": {"hidden": "bulk output"}}],
        "related_incidents": [{"incident_id": "incident", "affected_run_ids": ["index_fault", "rollback"]}],
        "execution": {"action": "partial_rebuild_index", "rollback_index_version": "snapshot"},
    }}))
    metrics = tmp_path / "report-metrics.json"
    metrics.write_text(json.dumps({"experiment_b": {"dual_source": {"cases": "archive/dual-source-cases.json"}}}))
    (tmp_path / "dual-source-cases.json").write_text(json.dumps({
        "q1": {"index_fault": {"run_id": "index_fault"}, "context_fault": "context_fault"}
    }))
    output = tmp_path / "report.html"
    result = write_report([trace], output, metrics=metrics, dossiers_dir=dossier, triage_dir=triage)
    source = output.read_text()
    data = ReportDocument(source).data()
    runs = data["runs"]
    story = data["stories"][0]
    assert result["stories"] == 2
    assert story["id"] == "q1"
    # 1. Fault and output-only baseline.
    index_fault = story["scenarios"]["index_fault"]
    fault = runs[index_fault["fault"]]
    assert (story["text"], story["as_of"], fault["answer"], fault["baseline"]) == (
        QUESTION["text"], QUESTION["as_of"], OLD["text"], "no_output_anomaly")
    # 2. First failing stage, exact verification projection, and revision diff.
    assert fault["first"] == "index"
    assert fault["index"] == {"version": "snapshot", "indexed_count": 2, "expected_passage_id": NEW["id"],
                              "expected_in_index": False, "document_snapshot_ids": [OLD["id"]],
                              "rollback": "prior-snapshot", "digest": "abc"}
    assert ["replace", "2", "3"] in story["diff"]
    assert [data["passages"][ref]["text"] for ref in story["revisions"]] == [OLD["text"], NEW["text"]]
    generation = story["scenarios"]["generation_fault"]
    assert runs[generation["fault"]]["verification"] == {"claims": ["限额为 2"], "support_scores": [0.2]}
    # 3. Counterfactuals can be sourced from companion exports and recorded stages.
    assert runs[story["dual"]["context_fault"]]["cause"] == "context_omission"
    assert runs[story["dual"]["manual_context_context_fault"]]["answer"] == NEW["text"]
    # 4. Recorded investigation, merged requests, and rollback pointer.
    log = data["investigations"][index_fault["investigations"][0]]
    assert log["steps"][0]["tool"] == "get_index_snapshot"
    assert log["related_incidents"][0]["count"] == 2
    assert log["execution"]["rollback_index_version"] == "snapshot"
    assert story["dossiers"] == ["archive"]
    # 5. A linked retest has the newer answer and citation.
    for scenario in story["scenarios"].values():
        assert runs[scenario["retest"]]["citations"] == [NEW["id"]]
    assert index_fault["repair"]["final_status"] == "pass"
    # 6. Both stable controls use the same recorded repair and rollback matches the old answer.
    before, after = index_fault["controls"][0]
    assert runs[before]["answer"] == runs[after]["answer"]
    assert runs[before]["parent"] == runs[after]["parent"] == "action"
    assert runs[index_fault["rollback"]]["answer"] == fault["answer"]
    assert "bulk output" not in source
    assert "hidden prompt" not in source


def test_report_limits_repeated_payload_and_escapes_raw_text(tmp_path):
    user_text = '</script><img src=x onerror="alert(1)">&\u2028\u2029'
    payload = "repeated raw prompt\n" * 350
    members = [OLD["id"], *(f"irrelevant@{n}" for n in range(440))]
    trace = tmp_path / "trace.sqlite3"
    store = Store(trace)
    try:
        store.put("catalog", "catalog", {"passages": [OLD, NEW]})
        unrelated = {"id": "unrelated@target", "doc_id": "unrelated", "text": "outside" * 100,
                     "title": "其他段落", "score": 0.19, "rank": 2}
        for n in range(200):
            _save_run(store, f"run-{n}", OLD, members, cause="stale_index",
                      answer=user_text, candidates=[OLD, unrelated], prompt=payload)
            store.put(f"audit-{n}", "answer_verification",
                      {"status": "fail", "claims": [user_text], "audit_calls": [payload]}, f"run-{n}")
    finally:
        store.close()
    report = tmp_path / "report.html"
    write_report([trace], report)
    source = report.read_text(encoding="utf-8")
    assert source.startswith("<!doctype html>")
    doc = ReportDocument(source)
    assert doc.sections == ["walkthrough", "overview", "dual", "gpu", "explorer"]
    assert list(doc.scripts) == ["report-data", "script"]
    assert not doc.external_resources
    assert "'unsafe-inline'" not in doc.policy
    script_hash = base64.b64encode(hashlib.sha256(doc.scripts["script"].encode()).digest()).decode()
    assert f"script-src 'sha256-{script_hash}'" in doc.policy
    assert user_text not in source
    assert r"\u003c/script\u003e" in doc.scripts["report-data"]
    assert "repeated raw prompt" not in source and "irrelevant@" not in source
    assert report.stat().st_size < 120_000
    data = doc.data()
    assert len(data["runs"]) == 200
    assert len(data["shared"]["index"]) == 1
    run = data["runs"][199]
    assert run["answer"] == user_text
    assert run["verification"]["claims"] == [user_text]
    assert run["candidates"][1][1:] == [2, 0.19]
    clipped = data["passages"][run["candidates"][1][0]]["text"]
    assert len(clipped) <= 145 and clipped.endswith("…")
