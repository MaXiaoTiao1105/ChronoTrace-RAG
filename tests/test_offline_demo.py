import json
from pathlib import Path
import subprocess
import sys

from rag_diag.storage.database import Store


def test_offline_demo_cli(tmp_path):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "offline"
    run = subprocess.run([sys.executable, "-m", "rag_diag.cli", "demo-offline",
                          "--sample", str(root / "data/sample/policy_revisions_v1.json"),
                          "--output", str(output)], check=True, capture_output=True, text=True, timeout=30)
    result = json.loads(run.stdout)
    assert (result["samples"], result["faults"], result["paired_cases"]) == (24, 48, 16)
    assert (output / "report.html").is_file()
    metrics = json.loads((output / "report-metrics.json").read_text())["experiment_b"]
    scores = metrics["diagnoses"]["simulated"]["all"]
    assert scores["structure_semantic"]["numerator"] == 48
    assert scores["final_output_root_cause"]["numerator"] == 0
    assert scores["ablation"]["candidates"] == {"numerator": 48, "denominator": 48}
    assert metrics["stable_controls"]["no_regression"] == {"numerator": 8, "denominator": 8}
    assert json.loads((output / "impact.json").read_text())["policy-01"]["requests"]
    assert json.loads((output / "incidents.json").read_text())
    store = Store(output / "trace.sqlite3", read_only=True)
    try:
        investigations = [r["payload"] for r in store.records(kind="agent_investigation")]
        assert any(r["dry_run"] and r["related_incidents"] for r in investigations)
        assert {r["execution"]["action"] for r in investigations if r["applied"]} == {
            "adjust_context", "rollback_prompt"}
        assert len(store.records(kind="dossier")) == 16
        assert any(r["payload"]["comparisons"]["stable_controls"] for r in store.records(kind="dossier"))
    finally:
        store.close()
