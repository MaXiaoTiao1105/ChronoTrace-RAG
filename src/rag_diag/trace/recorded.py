"""Repair recorded answers using only their supplied context and provenance."""
import hashlib
import json
from pathlib import Path
import subprocess
import uuid

from rag_diag.diagnosis.fact_graph import build_fact_graph
from rag_diag.repair.controller import RepairController
from rag_diag.storage.database import Store
from rag_diag.trace.input import normalize_record, context_bundle


def repair_record(store, run_id: str, generator, *, semantic=True):
    run = normalize_record(store.get(run_id))
    bundle = context_bundle(run["context"])
    expected = build_fact_graph(run["question"], bundle)
    expected["evidence_passages"] = bundle["evidence_passages"]
    verifier = getattr(generator, "verifier", None) if semantic else None
    if semantic and verifier is None:
        raise ValueError("Semantic mode requires a verifier")
    # Version/index root causes cannot be inferred without their stage records.
    # The imported candidate list is retained for diagnosis, never treated as gold.
    diagnosis = {"cause": None, "scope": "recorded_context_only",
                 "limitations": "No catalog or version chain supplied; version/index diagnosis not assessed."}
    return RepairController(store,
        lambda question, context, messages, mode: generator.generate_messages(messages, context),
        verifier=verifier).run({**run, "run_id":run_id, "expected_fact_graph":expected,
                               "require_citation":False, "diagnosis":diagnosis})


def repair_records(input_path: Path, output: Path, generation_model: str, *,
                   verifier_model=None, support_threshold=0.8, offset=0, limit=None):
    from rag_diag.generation.client import Generator
    from rag_diag.trace.replay import fingerprint
    from rag_diag.diagnosis.semantic import VERIFIER_VERSION
    import torch
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("Require offset >= 0 and limit >= 1")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Commit and synchronize code before repair")
    records = [normalize_record(json.loads(line)) for line in input_path.read_text().splitlines() if line.strip()]
    records = records[offset:None if limit is None else offset+limit]
    if not records:
        raise ValueError("No records selected")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    generator = Generator(generation_model, verifier_model=verifier_model, support_threshold=support_threshold)
    manifest = {"git_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                "git_branch":subprocess.check_output(["git","branch","--show-current"],text=True).strip(),
                "input_sha256":hashlib.sha256(input_path.read_bytes()).hexdigest(),
                "generation_model":fingerprint(generation_model), "seed":42,
                "mode":"semantic" if verifier_model else "graph", "offset":offset, "limit":limit,
                "question_ids":[r["question"]["id"] for r in records],
                "verifier_version":VERIFIER_VERSION if verifier_model else None,
                "verifier_model":fingerprint(verifier_model) if verifier_model else None,
                "support_threshold":support_threshold if verifier_model else None,
                "diagnosis_scope":"recorded_context_only"}
    store = Store(output/"trace.sqlite3")
    summaries = []
    try:
        store.put("manifest", "manifest", manifest)
        for run in records:
            rid = uuid.uuid4().hex
            store.put(rid, "run", run)
            result = repair_record(store, rid, generator, semantic=bool(verifier_model))
            summaries.append({"run_id":rid,"question_id":run["question"]["id"],
                "final_status":result["final_status"],"answer":result["answer"],"retries":len(result["attempts"])})
            print(json.dumps(summaries[-1]), flush=True)
    finally:
        store.close()
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2))
    (output/"summary.json").write_text(json.dumps(summaries, indent=2))
    return {"output":str(output),"requests":len(summaries)}
