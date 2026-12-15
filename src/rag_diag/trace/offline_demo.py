"""Replay a synthetic version chain through the recorded-evidence workflow."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess

from rag_diag.diagnosis.agent import investigate_and_propose
from rag_diag.diagnosis.dossier import build_dossier
from rag_diag.diagnosis.impact import document_impact
from rag_diag.diagnosis.incidents import consolidate_incidents
from rag_diag.diagnosis.root_cause import diagnose, diagnose_output
from rag_diag.diagnosis.semantic import VERIFIER_VERSION
from rag_diag.generation.prompts import PROMPT_VERSION, STALE_BIAS
from rag_diag.report.html import write_report
from rag_diag.storage.database import Store


MODEL = "deterministic-policy-replay-v1"
THRESHOLD = 0.8
FAULTS = {"index_fault": "stale_index", "context_fault": "context_omission",
          "generation_fault": "generation_conflict"}


def _record(store, case, stage, index, snapshot, *, answer_from=None, parent=None, prompt=PROMPT_VERSION):
    item, passages = case
    context = passages[snapshot]
    answer = item["acceptable_answers"][answer_from or snapshot][0]
    index_id = f'{item["id"]}-index-{index}'
    snapshot_data = store.get(index_id)
    rank = sorted(snapshot_data["passages"], key=lambda p: p["snapshot_date"], reverse=True)
    run = {"question": {"id": item["id"], "doc_id": item["doc_id"], "text": item["question"],
                        "as_of": item["as_of"]}, "index_version": index_id,
           "catalog_id": f'{item["id"]}-catalog', "index_passage_ids": [p["id"] for p in rank],
           "candidates": [{**p, "rank": pos} for pos, p in enumerate(rank, 1)],
           "context": [context], "answer": f'{answer} [{context["id"]}]',
           "citations": [context["id"]], "unknown_citations": [], "cited_passage_ids": [context["id"]],
           "citation_map": {context["id"]: context["id"]}, "prompt_version": prompt,
           "model_type": MODEL, "replay_stage": stage}
    run_id = f'{item["id"]}-{stage}'
    store.put(run_id, "run", run, parent)
    catalog = list(passages.values())
    check = None
    if snapshot == "after":
        score = float(answer in item["acceptable_answers"]["after"])
        # Exercise the saved verifier interface with explicitly synthetic scores.
        check = {"version": VERIFIER_VERSION, "source": MODEL, "support_threshold": THRESHOLD,
                 "status": "pass" if score else "fail", "reasons": [] if score else ["claim_not_supported"],
                 "claims": [f'{item["question"]} {answer}'],
                 "support_scores": [score], "evidence_passage_id": context["id"],
                 "support_input": f'{context["title"]}\n{context["text"]}'}
        store.put("verification-" + run_id, "answer_verification", check, run_id)
    structural = diagnose(run, catalog)
    semantic = diagnose(run, catalog, semantic_result=check)
    baseline = diagnose_output(run)
    store.put("diagnosis-" + run_id, "diagnosis", semantic, run_id)
    store.put("output-check-" + run_id, "diagnosis_output_only", baseline, run_id)
    evaluated = {"structure": structural["cause"], "structure_semantic": semantic["cause"],
                 "run_id": run_id, "output": baseline["finding"]}
    if stage in FAULTS:
        evaluated["expected"] = FAULTS[stage]
        evaluated["ablations"] = {}
        for field in ("index_passage_ids", "candidates"):
            reduced = {key: value for key, value in run.items() if key != field}
            result = diagnose(reduced, catalog, semantic_result=check)
            evaluated["ablations"][field] = result
            store.put(f"ablation-{field}-{run_id}", "diagnosis_ablation", result, run_id)
    return evaluated


def _prepare(store, item):
    passages = {
        phase: {"id": item["support_passage_ids"][phase], "doc_id": item["doc_id"],
                "title": item["topic"], "snapshot_date": item[phase]["date"], "text": item[phase]["text"]}
        for phase in ("before", "after")
    }
    store.put(f'{item["id"]}-catalog', "catalog", {"passages": list(passages.values())}, "manifest")
    for key, items in (("stale", [passages["before"]]), ("current", list(passages.values()))):
        store.put(f'{item["id"]}-index-{key}', "index", {"model": MODEL, "passages": items}, "manifest")
    _record(store, (item, passages), "normal", "current", "after")
    return item, passages


def _metric(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator}


def _grades(records):
    count = len(records)
    return {"total": count, "final_output_root_cause": _metric(0, count),
            "final_output_anomaly": _metric(sum(r["output"] != "no_output_anomaly" for r in records), count),
            **{key: _metric(sum(r[key] == r["expected"] for r in records), count)
               for key in ("structure", "structure_semantic")},
            "ablation": {key: _metric(sum(r["ablations"][key]["cause"] == "insufficient_evidence"
                                          for r in records), count)
                         for key in ("index_passage_ids", "candidates")}}


def demo_offline(sample, output):
    contents = sample.read_bytes()
    data = json.loads(contents)
    items = data["questions"]
    if not items or len({item["id"] for item in items}) != len(items):
        raise ValueError("Sample questions must have unique IDs")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Offline replay requires a new or empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    database = output / "trace.sqlite3"
    metrics = output / "report-metrics.json"
    commit = None
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=sample.resolve().parent,
            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    store = Store(database)
    pairs, checks, stable, affected = {}, {}, [], []
    try:
        store.put("manifest", "manifest", {"mode": "offline_simulation", "git_commit": commit, "seed": 42,
                  "data_version": data["metadata"]["version"], "sample_sha256": sha256(contents).hexdigest(),
                  "generation_model": MODEL, "index_version": MODEL, "k": 5,
                  "prompt_version": PROMPT_VERSION, "support_threshold": THRESHOLD})
        for item in items:
            case = _prepare(store, item)
            (affected if item["changed"] else stable).append(case)
        for case in affected:
            item, _ = case
            index = _record(store, case, "index_fault", "stale", "before")
            context = _record(store, case, "context_fault", "current", "before")
            generation = _record(store, case, "generation_fault", "current", "after",
                                 answer_from="before", prompt=STALE_BIAS)
            index_id, context_id = index["run_id"], context["run_id"]
            checks[item["id"]] = dict(zip(FAULTS, (index, context, generation), strict=True))
            pairs[item["id"]] = {
                "index_fault": index_id, "context_fault": context_id,
                "index_fix_index_fault": _record(store, case, "index_fix_index_fault", "current", "after",
                                               parent=index_id)["run_id"],
                "index_fix_context_fault": _record(store, case, "index_fix_context_fault", "current", "before",
                                                 parent=context_id)["run_id"],
                "manual_context_index_fault": _record(store, case, "manual_context_index_fault", "stale", "after",
                                                      parent=index_id)["run_id"],
                "manual_context_context_fault": _record(store, case, "manual_context_context_fault", "current", "after",
                                                        parent=context_id)["run_id"],
            }
        impacts = {item["doc_id"]: document_impact(store, item["doc_id"]) for item, _ in affected}
        incidents = consolidate_incidents(store)
        for position, case in enumerate(affected):
            item, _ = case
            targets = checks[item["id"]]
            instruction = "调查版本证据并恢复适用条款"
            investigate_and_propose(store, instruction, run_id=targets["index_fault"]["run_id"])
            action = investigate_and_propose(store, instruction, run_id=targets["context_fault"]["run_id"], apply=True)
            _record(store, case, "context_retest", "current", "after", parent=action["execution"]["repair_id"])
            if position < len(stable):
                for stage in ("control_before", "control_after"):
                    _record(store, stable[position], stage, "current", "after", parent=action["execution"]["repair_id"])
            prompt = investigate_and_propose(store, instruction, run_id=targets["generation_fault"]["run_id"], apply=True)
            _record(store, case, "prompt_retest", "current", "after", parent=prompt["execution"]["rollback_id"])
            build_dossier(store, item["doc_id"])
        results = [record for records in checks.values() for record in records.values()]
        totals = _grades(results)
        grades = {key: _grades([row[key] for row in checks.values()]) for key in FAULTS}
        def current(run_id):
            run = store.get(run_id)
            item = next(item for item in items if item["id"] == run["question"]["id"])
            return run["answer"].split(" [", 1)[0] in item["acceptable_answers"]["after"]

        dual_source = {"cases": pairs, "identical_old": _metric(
            sum(store.get(row["index_fault"])["answer"] == store.get(row["context_fault"])["answer"]
                for row in pairs.values()), len(pairs))}
        for metric, key in zip(
            ("index_rebuild_on_stale_index", "index_rebuild_on_missing_context",
             "manual_context_on_stale_index", "manual_context_on_missing_context"),
            ("index_fix_index_fault", "index_fix_context_fault", "manual_context_index_fault",
             "manual_context_context_fault"), strict=True
        ):
            dual_source[metric] = {"after": {"current_answer_match": _metric(
                sum(current(row[key]) for row in pairs.values()), len(pairs))}}
        controls = [case[0]["id"] for case in stable[:len(affected)]]
        frozen = {"mode": "offline_simulation", "commit": commit,
                  "experiment_b": {"diagnoses": {"simulated": {"all": totals, "by_fault": grades, "records": results}},
                                   "stable_controls": {"unique_questions": len(stable), "no_regression": _metric(
                                       sum(current(q + "-control_after") for q in controls if current(q + "-control_before")),
                                       sum(current(q + "-control_before") for q in controls))},
                                   "prompt_regression": {"manual_old_recovered": _metric(
                                       sum(current(item["id"] + "-prompt_retest") for item, _ in affected), len(affected))},
                                   "dual_source": dual_source}}
    finally:
        store.close()
    for path, value in [(metrics, frozen), (output / "impact.json", impacts), (output / "incidents.json", incidents)]:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report = write_report([database], output / "report.html", metrics=metrics)
    return {**report, "samples": len(items), "faults": totals["total"], "incidents": len(incidents)}
