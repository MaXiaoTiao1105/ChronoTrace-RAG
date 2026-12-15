import json
from html.parser import HTMLParser

from rag_diag.report.html import write_report
from rag_diag.storage.database import Store


class ReportDocument(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sections = []
        self.scripts = []
        self.in_data = False
        self.payload = ""
        self.external_resources = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "section":
            self.sections.append(attrs["id"])
        if tag == "script":
            self.scripts.append(attrs.get("id"))
            self.in_data = attrs.get("id") == "report-data"
        if "src" in attrs or (tag == "link" and "href" in attrs):
            self.external_resources.append(attrs)

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_data = False

    def handle_data(self, text):
        if self.in_data:
            self.payload += text


def test_report_embeds_all_sources_and_escapes_raw_text(tmp_path):
    user_text = '</script><img src=x onerror="alert(1)">&\u2028\u2029'
    databases = [tmp_path / f"{source}.sqlite3" for source in ("normal", "faults")]
    for path in databases:
        store = Store(path)
        try:
            run_id = path.stem
            old = {"id": "article@old", "doc_id": "article", "snapshot_date": "2025-01-01", "text": "旧版 2"}
            new = {**old, "id": "article@new", "snapshot_date": "2025-06-01", "text": f"新版 3 {user_text}"}
            store.put("catalog", "catalog", {"passages": [old, new]})
            store.put(run_id, "run", {"question": {"id": "q", "doc_id": "article", "text": user_text},
                                      "index_version": "snapshot", "index_passage_ids": [old["id"]],
                                      "answer": user_text, "candidates": [old], "context": [old]})
            store.put(f"diagnosis-{run_id}", "diagnosis", {"cause": "stale_index"}, run_id)
            store.put(f"verification-{run_id}", "answer_verification",
                      {"claims": [user_text], "support_scores": [0.2]}, run_id)
        finally:
            store.close()
    metrics = tmp_path / "metrics.json"
    metrics.write_text(json.dumps({"experiment_b": {"dual_source": {
        "cases": "local/archived/dual-source-cases.json"
    }}}))
    (tmp_path / "dual-source-cases.json").write_text(json.dumps({
        "q": {"index_fault": {"run_id": "faults", "answer": user_text}, "context_fault": "normal"}
    }))
    retrieval = tmp_path / "retrieval.json"
    retrieval.write_text(json.dumps({"manifest": {"budget_bytes": 268435456}, "settings": [
        {"method": "full", "peak_allocated_bytes": 123, "phase_median_ms": {"merge": 1.2}}
    ]}))
    dossiers, triage = tmp_path / "dossiers", tmp_path / "triage"
    dossiers.mkdir()
    triage.mkdir()
    (dossiers / "case.json").write_text(json.dumps({"dossier_id": "archive", "doc_id": "article",
                                                   "changes": [{"diff": user_text}]}))
    (triage / "case.json").write_text(json.dumps({"dry_run": {"investigation_id": "investigation",
                                                            "steps": [{"tool": user_text}]}, "apply": None}))
    output = tmp_path / "report.html"
    result = write_report(databases, output, metrics=metrics, retrieval_summary=retrieval,
                          dossiers_dir=dossiers, triage_dir=triage)
    assert result["runs"] == 2
    source = output.read_text(encoding="utf-8")
    doc = ReportDocument()
    doc.feed(source)
    assert source.startswith("<!doctype html>")
    assert doc.sections == ["overview", "replay", "dual", "audit", "gpu"]
    assert doc.scripts == ["report-data", None]
    assert not doc.external_resources
    assert user_text not in source
    assert r"\u003c/script\u003e" in doc.payload
    data = json.loads(doc.payload)
    run = data["runs"][1]
    assert run["answer"] == user_text
    assert run["first"] == "index"
    assert ["replace", "旧", "新"] in run["diff"]["parts"]
    assert "".join(part[2] for part in run["diff"]["parts"]) == new["text"]
    assert run["verification"]["support_scores"] == [0.2]
    assert data["dual"]["cases"]["q"]["index_fault"] == {"run_id": "faults", "answer": user_text}
    assert data["dossiers"][0]["changes"][0]["diff"] == user_text
    assert data["investigations"][0]["steps"][0]["tool"] == user_text
    assert data["budget"] == 256
    assert data["retrieval"][0]["phase_median_ms"]["merge"] == 1.2
