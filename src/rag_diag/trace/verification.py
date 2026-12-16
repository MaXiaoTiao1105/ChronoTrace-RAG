"""Recheck saved candidates without retrieval, reference answers or fresh generation."""
import hashlib
import json
from pathlib import Path
import subprocess
import uuid

from rag_diag.storage.database import Store


def verify_saved(database: Path, output: Path, generation_model: str, verifier_model: str,
                 *, offset=0, limit=None, repair=False, support_threshold=0.9,
                 contrastive=False, require_citation=True):
    from rag_diag.diagnosis.semantic import VERIFIER_VERSION, previous_snapshot
    from rag_diag.generation.client import Generator
    import torch
    from rag_diag.repair.runtime import repair_run
    from rag_diag.trace.replay import fingerprint
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("Require offset >= 0 and limit >= 1")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Commit and synchronize code before verification")
    source = Store(database, read_only=True)
    try:
        rows = source.records(kind="run")[offset:None if limit is None else offset+limit]
        if not rows:
            raise ValueError("No source runs selected")
        output.mkdir(parents=True, exist_ok=False)
        torch.manual_seed(42)
        generator = Generator(generation_model, verifier_model=verifier_model,
                              support_threshold=support_threshold)
        digest = hashlib.sha256()
        with database.open("rb") as handle:
            for block in iter(lambda: handle.read(8*1024*1024), b""):
                digest.update(block)
        manifest = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "git_branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                    "source_database": str(database), "source_sha256": digest.hexdigest(),
                    "source_run_ids": [r["id"] for r in rows], "offset": offset, "limit": limit,
                    "generation_model": fingerprint(generation_model), "verifier_model": fingerprint(verifier_model),
                    "support_threshold": support_threshold, "repair": repair, "seed": 42,
                    "verifier_version": VERIFIER_VERSION, "contrastive": contrastive,
                    "require_citation": require_citation}
        (output/"manifest.json").write_text(json.dumps(manifest, indent=2))
        store = Store(output/"trace.sqlite3")
        summaries = []
        copied_catalogs = set()
        try:
            store.put("manifest", "manifest", manifest)
            for row in rows:
                run = row["payload"]
                catalog_id = run.get("catalog_id", "catalog")
                catalog_record = source.get(catalog_id)
                catalog = catalog_record["passages"]
                if catalog_id not in copied_catalogs:
                    store.put(catalog_id, "catalog", catalog_record)
                    copied_catalogs.add(catalog_id)
                rid = uuid.uuid4().hex
                store.put(rid, "run", {**run, "source_run_id": row["id"]})
                if repair:
                    result = repair_run(store, rid, catalog, generator, contrastive=contrastive,
                                        require_citation=require_citation)
                    status, answer = result["final_status"], result["answer"]
                else:
                    eligible = [p for p in catalog if p["doc_id"] == run["question"]["doc_id"]
                                and p["snapshot_date"] <= run["question"]["as_of"]]
                    passage = max(eligible, key=lambda p:p["snapshot_date"]) if eligible else None
                    grounded = passage and any(p.get("id") == passage["id"] and p.get("text") == passage["text"] for p in run["context"])
                    if grounded:
                        prior = previous_snapshot(eligible, passage) if contrastive else None
                        result = (generator.verifier(run["question"], passage, run["answer"], previous_passage=prior)
                                  if prior else generator.verifier(run["question"], passage, run["answer"]))
                    else:
                        result = {"status":"review", "reasons":["applicable_evidence_missing"], "retryable":False}
                    store.put("verification-"+rid, "answer_verification", result, rid)
                    status, answer = result["status"], run["answer"]
                summaries.append({"run_id":rid, "source_run_id":row["id"],
                                  "question_id":run["question"]["id"], "status":status, "answer":answer})
                print(json.dumps(summaries[-1]), flush=True)
        finally:
            store.close()
        summary = {"manifest":manifest, "requests":summaries}
        (output/"summary.json").write_text(json.dumps(summary, indent=2))
        return {"output":str(output), "requests":len(summaries)}
    finally:
        source.close()
