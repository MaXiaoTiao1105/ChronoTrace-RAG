"""Minimal healthy -> stale index -> diagnose -> restore workflow."""

import gc
import hashlib
from importlib.metadata import version
import json
import random
import subprocess
import time
import uuid
from pathlib import Path

import torch

from rag_diag.diagnosis.root_cause import diagnose, diagnose_output
from rag_diag.diagnosis.fact_graph import build_fact_graph, validate_answer_graph
from rag_diag.embedding.encoder import encode
from rag_diag.generation.client import Generator
from rag_diag.retrieval.exact import ExactIndex
from rag_diag.retrieval.full_matrix import select_context
from rag_diag.storage.database import Store


def fingerprint(directory: str) -> dict:
    root = Path(directory)
    files = sorted(set(root.glob("*.safetensors")) | set(root.glob("*.bin")) | set(root.glob("*.json")) |
                   set(root.glob("*.txt")))
    if not list(root.glob("*.safetensors")) and not list(root.glob("*.bin")):
        raise ValueError(f"No local model weights in {root}")
    checksums = {}
    for path in files:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        checksums[path.name] = digest.hexdigest()
    identity = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    return {"identity": identity, "files": checksums}


def demo(sample_path: Path, output: Path, embedding_model: str,
         generation_model: str, seed: int, k: int,
         baseline_only: bool = False, limit: int | None = None, *,
         block_size: int | None = None, verifier_model=None, support_threshold=0.9) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("This workflow requires CUDA for encoding, retrieval and generation")
    if k < 1 or (block_size is not None and block_size < k):
        raise ValueError("Require k >= 1 and block size >= k")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Commit core changes and synchronize checkouts before running")
    sample = json.loads(sample_path.read_text())
    passages, questions = sample["passages"], sample["questions"]
    if limit is not None:
        if limit < 1 or not baseline_only:
            raise ValueError("A positive limit is supported only for baseline smoke runs")
        questions = questions[:limit]
    if not passages or not questions:
        raise ValueError("Sample must contain passages and questions")
    output.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    print("Fingerprinting local models...", flush=True)
    provenance = {"git_commit": commit,
                  "git_branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                  "dataset": sample["dataset"], "seed": seed,
                  "sample_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
                  "sample_seed": sample["seed"], "torch_version": torch.__version__,
                  "transformers_version": version("transformers"),
                  "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                  "embedding_model": fingerprint(embedding_model),
                  "generation_model": fingerprint(generation_model), "k": k,
                  "retrieval_block_size": block_size,
                  "date_policy": sample["date_policy"],
                  "mode": "baseline" if baseline_only else "demo",
                  "split": sample.get("split", "legacy-demo"),
                  "question_ids": [q["id"] for q in questions], "limit": limit}
    if verifier_model:
        provenance["verifier"] = {"model": fingerprint(str(verifier_model)),
                                  "support_threshold": support_threshold, "version": "question-support-v2"}
    (output / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print("Encoding passages and queries on CUDA...", flush=True)
    docs, queries = encode(passages, questions, embedding_model)
    torch.save({"documents": docs, "queries": queries,
                "passage_ids": [p["id"] for p in passages],
                "question_ids": [q["id"] for q in questions]}, output / "vectors.pt")
    gc.collect()
    torch.cuda.empty_cache()
    oldest = {}
    for i, p in enumerate(passages):
        previous = oldest.get(p["doc_id"])
        if previous is None or p["snapshot_date"] < passages[previous]["snapshot_date"]:
            oldest[p["doc_id"]] = i
    indexes = {"new": list(range(len(passages)))}
    if not baseline_only:
        indexes["old"] = list(oldest.values())
    store = Store(output / "trace.sqlite3")
    try:
        prepared = {}
        for name, indices in indexes.items():
            snapshot = {"name": name, "passages": [passages[i] for i in indices],
                        "vector_rows": indices, "vector_file": "vectors.pt"}
            prepared[name] = ExactIndex(docs[indices], snapshot["passages"])
            (output / f"index-{name}.json").write_text(json.dumps(snapshot, indent=2) + "\n")
            store.put(f"index-{name}", "index", snapshot)
        store.put("catalog", "catalog", {"passages": passages})
        store.put("manifest", "manifest", provenance)
        print("Loading local generation model on CUDA...", flush=True)
        generator = Generator(generation_model, verifier_model=verifier_model,
                              support_threshold=support_threshold)
        summaries = []

        def run(qi: int, name: str, parent=None) -> str:
            question = questions[qi]
            index = prepared[name]
            torch.cuda.synchronize()
            start = time.perf_counter()
            candidates = index.search(queries[qi:qi + 1], [question["as_of"]], k,
                                      block_size=block_size).candidates[0]
            context = select_context(candidates, index.passages, question["as_of"], question["doc_id"])
            torch.cuda.synchronize()
            retrieval_seconds = time.perf_counter() - start
            generated = generator.answer(question, context)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            rid = uuid.uuid4().hex
            evidence = {"question": question, "index_version": f"index-{name}",
                        "index_passage_ids": [passages[i]["id"] for i in indexes[name]],
                        "candidates": candidates, "context": context, **generated,
                        "retrieval_seconds": retrieval_seconds,
                        "generation_seconds": elapsed - retrieval_seconds,
                        "total_seconds": elapsed, "manifest_id": "manifest"}
            expected = max((p for p in passages if p["doc_id"] == question["doc_id"]
                            and p["snapshot_date"] <= question["as_of"]),
                           key=lambda p: p["snapshot_date"])
            evidence["fact_graph_expected"] = build_fact_graph(question, expected)
            evidence["fact_check"] = validate_answer_graph(
                question, evidence["fact_graph_expected"], generated["answer"],
                generated.get("cited_passage_ids"))
            store.put(rid, "run", evidence, parent)
            diagnosis = diagnose(evidence, store.get("catalog")["passages"])
            store.put(f"diagnosis-{rid}", "diagnosis", diagnosis, rid)
            store.put(f"output-check-{rid}", "diagnosis_output_only", diagnose_output(evidence), rid)
            summaries.append({"run_id": rid, "question_id": question["id"],
                              "index": name, "answer": generated["answer"],
                              "cause": diagnosis["cause"]})
            print(json.dumps(summaries[-1]), flush=True)
            return rid

        for qi in range(len(questions)):
            rid = run(qi, "new")
            from rag_diag.repair.runtime import repair_run
            result = repair_run(store, rid, passages, generator)
            summaries[-1].update(final_status=result["final_status"],
                                 retries=len(result["attempts"]), final_answer=result.get("answer"))
        if baseline_only:
            summary = {"output": str(output), "git_commit": commit, "mode": "baseline",
                       "split": sample.get("split", "legacy-demo"), "runs": summaries}
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            return summary
        faulty = run(0, "old")
        diagnosis = store.get(f"diagnosis-{faulty}")
        if diagnosis["cause"] != "stale_index":
            raise RuntimeError("Evidence does not justify an index restoration")
        action = uuid.uuid4().hex
        store.put(action, "repair", {"from_index": "index-old", "to_index": "index-new",
                                   "reason": diagnosis, "rollback_index": "index-old"}, faulty)
        run(0, "new", action)
        for qi, question in enumerate(questions):
            if question["id"].endswith("-stable"):
                run(qi, "new", action)
        summary = {"output": str(output), "git_commit": commit, "runs": summaries,
                   "repair_id": action, "rollback_index": "index-old"}
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        return summary
    finally:
        store.close()
