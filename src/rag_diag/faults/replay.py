"""Replay version faults and paired repairs using recorded vectors and live generation."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import uuid

import torch

from rag_diag.diagnosis.root_cause import diagnose, diagnose_output
from rag_diag.diagnosis.fact_graph import build_fact_graph, validate_answer_graph
from rag_diag.generation.client import Generator
from rag_diag.retrieval.exact import ExactIndex
from rag_diag.retrieval.full_matrix import select_context
from rag_diag.storage.database import Store
from rag_diag.trace.replay import fingerprint
from rag_diag.repair.controller import plan_repair


def digest(path):
    with path.open("rb") as handle:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(handle, "sha256").hexdigest()
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


@lru_cache(maxsize=2)
def load(source, sample_path):
    manifest = json.loads((source / "manifest.json").read_text())
    if digest(sample_path) != manifest["sample_sha256"]:
        raise ValueError(f"Sample checksum differs from {source}/manifest.json")
    archive = source / "vectors.pt"
    tensors = torch.load(archive, weights_only=True, map_location="cpu")
    sample = json.loads(sample_path.read_text())
    catalog = sample["passages"]
    if [p["id"] for p in catalog] != tensors["passage_ids"]:
        raise ValueError("Passages differ from the recorded vector rows")
    questions = {q["id"]: q for q in sample["questions"]}
    queries = dict(zip(tensors["question_ids"], tensors["queries"], strict=True))
    provenance = {"source_commit": manifest["git_commit"], "dataset": sample["dataset"],
                  "sample_sha256": manifest["sample_sha256"], "vectors_sha256": digest(archive),
                  "embedding_model": manifest["embedding_model"], "k": manifest["k"]}
    return catalog, questions, queries, tensors["documents"], provenance


def record(store, catalog, catalog_id, index, index_id, query, question, generator, k, *,
           drop_current=False, direct_support=None, stale_reply=None, parent=None,
           mode="exact-id", repair_attempt=0, repair_reason=None):
    start = time.perf_counter()
    candidates = index.search(query.unsqueeze(0), [question["as_of"]], k).candidates[0]
    context = select_context(candidates, index.passages, question["as_of"], question["doc_id"])
    if drop_current:
        expected = max((p for p in catalog if p["doc_id"] == question["doc_id"]
                        and p["snapshot_date"] <= question["as_of"]), key=lambda p: p["snapshot_date"])
        if len(context) != 1 or context[0]["id"] != expected["id"]:
            raise ValueError("The applicable passage must be selected before injecting its omission")
        previous = [p for p in candidates if p["doc_id"] == question["doc_id"]
                    and p["snapshot_date"] < context[0]["snapshot_date"]]
        if not previous:
            raise ValueError("Context omission requires an older passage in the same top-k")
        context = [max(previous, key=lambda p: p["snapshot_date"])]
    if direct_support is not None:
        context = [direct_support]
    retrieval_seconds = time.perf_counter() - start
    expected = max((p for p in catalog if p["doc_id"] == question["doc_id"]
                    and p["snapshot_date"] <= question["as_of"]),
                   key=lambda p: p["snapshot_date"])
    if repair_reason is None:
        raw = generator.answer(question, context, mode=mode)
    else:
        raw = generator.repair_answer(
            question, context, build_fact_graph(question, expected), repair_reason,
            ["[2024-09-01]", "[doc_id@date]", "[full passage ID]"])
    torch.cuda.synchronize()
    answer = raw.copy()
    if stale_reply is not None:
        # Simulate a stale answer after real generation. Keep the original model
        # output and its token counts, and leave the current citation in place.
        if len(context) != 1:
            raise ValueError("Stale generation injection requires one context passage")
        label, current_id = next(iter(raw["citation_map"].items()))
        stale_body = re.sub(r"\[[^\[\]]+\]", "", stale_reply).strip()
        if not stale_body:
            raise ValueError("The stale reply must contain answer text")
        answer.update(answer=f"{stale_body} [{label}]", citations=[label],
                      unknown_citations=[], cited_passage_ids=[current_id])
    rid = uuid.uuid4().hex
    evidence = {"question": question, "index_version": index_id,
                "catalog_id": catalog_id,
                "index_passage_ids": [p["id"] for p in index.passages],
                "candidates": candidates, "context": context, **answer,
                "actual_model_answer": raw["answer"], "retrieval_seconds": retrieval_seconds,
                "total_seconds": time.perf_counter() - start,
                "repair_attempt": repair_attempt, "attempt": repair_attempt,
                "repair_reason": repair_reason, "retry_reason": repair_reason}
    evidence["generation_seconds"] = evidence["total_seconds"] - retrieval_seconds
    evidence["generation_time"] = evidence["generation_seconds"]
    evidence["fact_graph_expected"] = build_fact_graph(question, expected)
    evidence["fact_check"] = validate_answer_graph(
        question, evidence["fact_graph_expected"], evidence["answer"], evidence.get("cited_passage_ids"))
    store.put(rid, "run", evidence, parent)
    diagnosis = diagnose(evidence, catalog)
    store.put(f"diagnosis-{rid}", "diagnosis", diagnosis, rid)
    output_rule = diagnose_output(evidence)
    store.put(f"output-check-{rid}", "diagnosis_output_only", output_rule, rid)
    print("  候选    " + ", ".join(p["id"] for p in candidates), flush=True)
    return {"run_id": rid, "answer": answer["answer"], "context": [p["id"] for p in context],
            "index_version": index_id,
            "cause": diagnosis["cause"], "output_rule": output_rule["finding"],
            "fact_status": evidence["fact_check"]["status"],
            "fact_reasons": evidence["fact_check"]["reasons"]}


def replay_case(store, generator, case):
    qid = case["question_id"]
    catalog, questions, queries, docs, provenance = load(Path(case["source"]), Path(case["sample"]))
    catalog_id = f"{qid}-catalog"
    store.put(catalog_id, "catalog", {"passages": catalog, **provenance}, "manifest")
    question = questions[qid]
    current = max((p for p in catalog if p["doc_id"] == question["doc_id"]
                   and p["snapshot_date"] <= question["as_of"]), key=lambda p: p["snapshot_date"])
    retained = [i for i, p in enumerate(catalog) if p["doc_id"] != question["doc_id"]
                or p["snapshot_date"] < current["snapshot_date"]]
    new, old = ExactIndex(docs, catalog), ExactIndex(docs[retained], [catalog[i] for i in retained])
    new_id, old_id = f"{qid}-current-index", f"{qid}-outdated-index"
    for index, index_id in ((new, new_id), (old, old_id)):
        store.put(index_id, "index", {**provenance, "passages": index.passages}, "manifest")

    experiment = {}
    labels = {}

    def run(stage, title, index, index_id, query_id=qid, parent=None, **changes):
        print(f"\n[{query_id}] {title}", flush=True)
        result = record(store, catalog, catalog_id, index, index_id, queries[query_id],
                        questions[query_id], generator, provenance["k"], parent=parent, **changes)
        experiment[stage] = result
        print(f"  上下文  {', '.join(result['context']) or '空'}", flush=True)
        print(f"  回答    {result['answer']}", flush=True)
        print(f"  诊断    {result['cause']}    请求 {result['run_id']}", flush=True)
        return result

    def repair_fault(stage, faulty, *, index, index_id, support=None):
        """Repair evidence according to the diagnosed stage and retry generation.

        Each attempt is a normal trace record.  If deterministic generation still
        fails the fact graph after the retry budget, a review record retains all
        attempt IDs and their evidence for a human decision.
        """
        cause = {"index_fault": "stale_index", "context_fault": "context_omission",
                 "generation_fault": "generation_conflict"}.get(stage, stage)
        plan = plan_repair(cause, evidence={"fault_run_id": faulty["run_id"]})
        action = f"{qid}-{stage}-fact-repair"
        store.put(action, "repair", {
            "repair_plan": plan, "repair_action": plan["action"],
            "action": "fact_graph_repair_and_retry", "fault_stage": stage,
            "fault_run_id": faulty["run_id"], "reason": faulty.get("fact_reasons", []),
            "retry_reason": faulty.get("fact_reasons", []),
            "max_retries": 2, "from_index": faulty.get("index_version"),
            "to_index": index_id, "support_id": support.get("id") if support else None,
        }, faulty["run_id"])
        attempts = []
        parent_id = action
        # The first retry uses the strict citation prompt; the second allows the
        # established date citation format, which the validator normalizes.
        for attempt, prompt_mode in enumerate(("exact-id", "original"), start=1):
            result = run(f"{stage}_fact_retry_{attempt}",
                         f"{stage} · 事实图修复重试 {attempt}", index, index_id,
                         parent=parent_id, mode=prompt_mode,
                         repair_attempt=attempt,
                         repair_reason=faulty.get("fact_reasons", []))
            attempts.append(result)
            if result["fact_status"] == "pass":
                store.put(f"{action}-accepted", "repair_acceptance", {
                    "status": "pass", "attempt": attempt, "run_id": result["run_id"],
                    "attempts": [x["run_id"] for x in attempts]}, result["run_id"])
                return result
            parent_id = result["run_id"]
            if result["fact_status"] != "fail":
                break
        review = {"status": "review", "fault_stage": stage,
                  "fault_run_id": faulty["run_id"],
                  "attempts": [x["run_id"] for x in attempts],
                  "fact_checks": [x["fact_status"] for x in attempts],
                  "reasons": [x["fact_reasons"] for x in attempts]}
        store.put(f"{action}-review", "repair_review", review, parent_id)
        return {"status": "review", "run_id": f"{action}-review",
                "fact_status": "review", "fact_reasons": review["reasons"]}

    run("normal", "正常回答", new, new_id)
    index_fault = run("index_fault", "故障一 · 使用旧索引", old, old_id)
    context_fault = run("context_fault", "故障二 · 丢弃新版段落", new, new_id, drop_current=True)
    generation_fault = run("generation_fault", "故障三 · 生成后模拟旧答案", new, new_id,
                           stale_reply=index_fault["answer"])
    labels[index_fault["run_id"]] = "stale_index"
    labels[context_fault["run_id"]] = "context_omission"
    labels[generation_fault["run_id"]] = "simulated_stale_generation_output"

    # Drive the same closed loop for every injected fault.  Retrieval/context
    # faults are repaired by restoring the current index or passage; generation
    # faults keep the repaired context and only regenerate the answer.
    support = next(p for p in catalog if p["id"] == case["support_id"])
    repair_fault("index_fault", index_fault, index=new, index_id=new_id, support=support)
    repair_fault("context_fault", context_fault, index=new, index_id=new_id, support=support)
    repair_fault("generation_fault", generation_fault, index=new, index_id=new_id, support=support)

    action = f"{qid}-repair"
    store.put(action, "repair", {"action": "restore the updated document's index rows",
                                "document": question["doc_id"], "from_index": old_id,
                                "to_index": new_id, "rollback_index": old_id}, index_fault["run_id"])
    if support["id"] != current["id"]:
        raise ValueError(f"Repair passage does not match the applicable version for {qid}")
    run("index_fix_index_fault", "修复旧索引", new, new_id, parent=action)
    run("index_fix_context_fault", "对丢段故障也换回新索引", new, new_id,
        drop_current=True, parent=context_fault["run_id"])
    run("manual_context_index_fault", "保留旧索引，直接提供新版段落", old, old_id,
        direct_support=support, parent=index_fault["run_id"])
    run("manual_context_context_fault", "修复丢段，直接提供新版段落", new, new_id,
        direct_support=support, parent=context_fault["run_id"])
    run("generation_replay", "恢复正常生成", new, new_id, parent=generation_fault["run_id"])
    run("rollback", "撤销索引修复", old, old_id, parent=action)
    if control := case.get("control_id"):
        run("control_before", "稳定题 · 修复前", old, old_id, query_id=control)
        run("control_after", "稳定题 · 修复后", new, new_id, query_id=control, parent=action)
    return experiment, labels


def replay_faults(cases_path: Path, model_path: Path, output: Path):
    cases = json.loads(cases_path.read_text())
    if not cases or len({case["question_id"] for case in cases}) != len(cases):
        raise ValueError("Provide at least one case and unique question IDs")
    if not torch.cuda.is_available():
        raise RuntimeError("Fault replay requires CUDA")
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Commit changes before recording a replay")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    manifest = {
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        "seed": 42, "cases_sha256": digest(cases_path), "generation_model": fingerprint(str(model_path)),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "cuda": torch.version.cuda, "prompt_mode": "exact-id",
    }
    generator = Generator(str(model_path))
    summary = {}
    labels = {}
    store = Store(output / "trace.sqlite3")
    try:
        store.put("manifest", "manifest", manifest)
        for case in cases:
            try:
                experiment, case_labels = replay_case(store, generator, case)
            except ValueError as error:
                experiment, case_labels = {"skipped": {"reason": str(error)}}, {}
                print(f"[{case['question_id']}] skipped: {error}", flush=True)
            summary[case["question_id"]] = experiment
            labels.update(case_labels)
    finally:
        store.close()
        load.cache_clear()
    (output / "fault-labels.json").write_text(json.dumps(labels, indent=2) + "\n")
    (output / "summary.json").write_text(json.dumps({"manifest": manifest, "cases": summary}, indent=2) + "\n")
    return {"output": str(output), "cases": len(summary), "faults": len(labels)}
