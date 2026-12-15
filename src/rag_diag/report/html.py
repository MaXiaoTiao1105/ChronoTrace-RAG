"""Build a compact, self-contained console from recorded replay evidence."""

from base64 import b64encode
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from hashlib import sha256
import json
from pathlib import Path
import re

from rag_diag.diagnosis.incidents import ACTIONS
from rag_diag.diagnosis.root_cause import diagnose_output
from rag_diag.storage.database import Store


UNREPORTED = "未记录"
FAULT_STAGES = {
    "index_fault": "stale_index",
    "context_fault": "context_omission",
    "generation_fault": "generation_conflict",
}
E2E_STAGES = {
    "healthy": "normal", "stale_index": "index_fault",
    "context_omission": "context_fault", "prompt_regression": "generation_fault",
}
RETEST_STAGES = {
    "index_fault": ("index_fix_index_fault",),
    "context_fault": ("manual_context_context_fault", "context_retest"),
    "generation_fault": ("generation_replay", "prompt_retest"),
}
PAIR_STAGES = (
    "index_fault", "context_fault", "index_fix_index_fault", "index_fix_context_fault",
    "manual_context_index_fault", "manual_context_context_fault",
)
VERIFICATION_FIELDS = (
    "version", "status", "reasons", "requirements", "claims", "support_scores",
    "support_threshold", "evidence_passage_id",
)
ACTION_FIELDS = (
    "action", "repair_action", "stage", "expected_passage", "index_version", "from_index",
    "parent_index_version", "rollback_index_version", "prompt_version", "from_prompt_version",
    "rollback_prompt_version", "rollback_run_id", "repair_id", "rollback_id",
)
TOKEN = re.compile(r"[\u3400-\u9fff]|[^\W\u3400-\u9fff]+|\s+|[^\w\s]")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else {}


def _pick(row, fields):
    return {key: row[key] for key in fields if row.get(key) is not None}


def _diff(before, after):
    old, new = TOKEN.findall(before), TOKEN.findall(after)
    return [[op, "".join(old[i:j]), "".join(new[k:l]) if op != "equal" else ""]
            for op, i, j, k, l in SequenceMatcher(None, old, new).get_opcodes()]


def _optional_records(directory, key):
    if directory is None:
        return {}
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    result = {}
    for path in sorted(directory.glob("*.json")):
        payload = _read(path)
        entries = [payload] if key in payload else [payload.get("dry_run"), payload.get("apply")]
        result.update((entry[key], entry) for entry in entries if entry and key in entry)
    return result


def _index_summary(run, snapshot, question, expected, document_ids):
    members = run.get("index_passage_ids")
    if members is None and snapshot.get("passages") is not None:
        members = [p["id"] for p in snapshot["passages"]]
    doc = question.get("doc_id")
    return {
        "version": run.get("index_version"),
        "indexed_count": len(members) if members is not None else None,
        "expected_passage_id": expected,
        "expected_in_index": expected in members if expected and members is not None else None,
        "document_snapshot_ids": [pid for pid in members or []
                                  if pid in document_ids or (doc and pid.startswith(f"{doc}@"))],
        "rollback": snapshot.get("rollback_index_version"),
        "digest": snapshot.get("vectors_sha256"),
    }


def _action(payload):
    action = _pick(payload, ACTION_FIELDS)
    for key in ("context", "rollback_context"):
        if key in payload:
            action[key] = [p.get("id") for p in payload[key]]
    return action


def _field_ids(items):
    return [p.get("id") for p in items or []]


def _incident(item):
    return {"id": item["incident_id"], "count": len(set(item.get("affected_run_ids", []))),
            **_pick(item, ("trigger_change", "suggested_action", "root_cause", "earliest_stage"))}


def _investigation(item):
    steps = []
    for step in item.get("steps", []):
        refs = step.get("evidence_refs", [])
        steps.append({**_pick(step, ("tool", "elapsed_ms")),
                      "input": _pick(step.get("input") or {}, ("run_id", "doc_id", "version")),
                      "evidence_refs": refs[:12], "reference_count": len(refs)})
    return {**_pick(item, ("investigation_id", "mode", "dry_run", "run_id", "doc_id",
                           "applied", "review_reason", "cause")),
            "steps": steps, "related_incidents": [_incident(i) for i in item.get("related_incidents", [])],
            "proposal": _action(item.get("proposal") or {}), "execution": _action(item.get("execution") or {})}


def _read_traces(databases):
    runs, investigations, dossiers, actions, accepted = [], {}, {}, {}, {}
    questions, histories, passages, passage_keys = {}, {}, [], {}

    def passage(item, *, full):
        body = item.get("text") or ""
        if not full and len(body) > 144:
            body = body[:144].rstrip() + "…"
        key = (item.get("id"), item.get("snapshot_date"), item.get("title"), body)
        if key not in passage_keys:
            passage_keys[key] = len(passages)
            passages.append(dict(zip(("id", "snapshot_date", "title", "text"), key, strict=True)))
        return passage_keys[key]

    for source, path in enumerate(map(Path, databases)):
        store = Store(path, read_only=True)
        try:
            records = store.records()
        finally:
            store.close()
        by_id = {row["id"]: row["payload"] for row in records}
        children = {(row["kind"], row["parent_id"]): row["payload"] for row in records}
        manifest = by_id.get("manifest", {})
        model = manifest.get("generation_model")
        if isinstance(model, dict):
            model = model.get("identity")
        catalogs = {}
        for row in records:
            run_id, kind, payload = row["id"], row["kind"], row["payload"]
            parent = row["parent_id"]
            if kind == "agent_investigation":
                investigations[run_id] = payload
            elif kind == "dossier":
                dossiers[run_id] = payload
            elif kind in ("repair", "rollback"):
                actions[source, run_id] = {"id": run_id, "kind": kind, "parent": parent, **_action(payload)}
            elif kind in ("repair_acceptance", "repair_review"):
                accepted[source, parent] = {
                    "id": run_id, **_pick(payload, ("answer", "index_version", "final_status", "prompt_version")),
                    "citations": payload.get("cited_passage_ids") or payload.get("citations", []),
                    "attempts": [{**_pick(attempt, ("attempt", "repair_action", "answer", "retry_reason")),
                                  "status": (attempt.get("fact_check") or {}).get("status")}
                                 for attempt in payload.get("attempts", [])],
                }
            elif kind == "run":
                question = payload.get("question") or {}
                qid = question.get("id") or run_id
                questions.setdefault(qid, {"id": qid, **_pick(question, ("doc_id", "text", "as_of"))})
                diagnosed = children.get(("diagnosis", run_id), {})
                index = by_id.get(payload.get("index_version"), {})
                catalog_id = payload.get("catalog_id", "catalog")
                doc = question.get("doc_id")
                history_key = (source, catalog_id, doc, question.get("as_of"))
                if history_key not in catalogs:
                    history = sorted(
                        (p for p in by_id.get(catalog_id, {}).get("passages", [])
                         if doc and p.get("doc_id") == doc and p.get("snapshot_date")
                         and (not question.get("as_of") or p["snapshot_date"] <= question["as_of"])),
                        key=lambda p: p["snapshot_date"])
                    catalogs[history_key] = history
                    if history:
                        previous = histories.setdefault(qid, {}).get(source, [])
                        if len(history) > len(previous):
                            histories[qid][source] = [passage(p, full=True) for p in history]
                history = catalogs[history_key]
                expected = diagnosed.get("expected_passage") or (history[-1]["id"] if history else None)
                stage = payload.get("replay_stage")
                if not stage and manifest.get("question") and run_id in E2E_STAGES:
                    stage = E2E_STAGES[run_id]
                baseline = children.get(("diagnosis_output_only", run_id))
                verification = children.get(("answer_verification", run_id))
                first = ACTIONS.get(diagnosed.get("cause"), (None, None))[0]
                runs.append({
                    "id": run_id, "parent": parent, "source": source, "question_id": qid, "stage": stage,
                    "cause": diagnosed.get("cause"), "first": first, "missing": diagnosed.get("missing_fields"),
                    "index": _index_summary(payload, index, question, expected, {p["id"] for p in history}),
                    "candidates": [[passage(p, full=bool(doc and (p.get("doc_id") == doc or
                                            p.get("id", "").startswith(f"{doc}@")))),
                                    p.get("rank"), p.get("score")] for p in payload["candidates"]]
                    if payload.get("candidates") is not None else None,
                    "context": [passage(p, full=True) for p in payload["context"]]
                    if payload.get("context") is not None else None,
                    "baseline": (baseline or diagnose_output(payload)).get("finding"),
                    "answer": payload.get("answer"), "citations": payload.get("citations"),
                    "unresolved": payload.get("unknown_citations") or None,
                    "resolved": payload.get("cited_passage_ids"),
                    "prompt_version": payload.get("prompt_version"),
                    "injection": payload.get("injection_mode") or
                    (manifest.get("generation_fault_mode") if stage == "generation_fault" else None),
                    "model": model or payload.get("model_type"),
                    "verification": _pick(verification, VERIFICATION_FIELDS) if verification else None,
                    "status": (payload.get("fact_check") or {}).get("status"),
                })
    return runs, questions, histories, passages, passage, investigations, dossiers, actions, accepted


def _comparison(row):
    if not isinstance(row, dict):
        return UNREPORTED
    if "numerator" not in row or not row.get("denominator"):
        return UNREPORTED
    return f'{row["numerator"]}/{row["denominator"]}'


def _overview(metrics, runs):
    experiment = metrics.get("experiment_b", {})
    diagnosis = experiment.get("diagnoses", {})
    simulated = diagnosis.get("simulated", {})
    overall = simulated.get("all", {})
    groups = {"全部模拟故障": overall, **simulated.get("by_fault", {})}
    grades = []
    for label, group in groups.items():
        ablation = group.get("ablation", {})
        grades.append([label, *(_comparison(group.get(k)) for k in
                                ("final_output_anomaly", "final_output_root_cause")),
                       *(_comparison(ablation.get(k)) for k in ("index_passage_ids", "candidates")),
                       _comparison(group.get("structure")), _comparison(group.get("structure_semantic"))])
    outcomes = []
    for name, label in (
        ("local_index_rebuild", "局部索引重建"), ("index_rollback", "索引回滚"),
        ("stable_controls", "稳定对照"),
    ):
        item = experiment.get(name, {})
        outcomes.append([label, _comparison(item.get("wrong_answer_recovery")),
                         _comparison(item.get("no_regression")), _comparison(item.get("old_answer_return"))])
    prompt = experiment.get("prompt_regression", {})
    if prompt:
        outcomes.append(["Prompt 回滚（确认旧值）", _comparison(prompt.get("manual_old_recovered")),
                         UNREPORTED, UNREPORTED])
    normal = experiment.get("normal_qa", {}).get("all", {})
    before = normal.get("before", {})
    sample = before.get("current_answer_match", {}).get("denominator")
    distribution = Counter(record.get("structure_semantic") for record in simulated.get("records", []))
    if not distribution:
        distribution = Counter(run["cause"] for run in runs if run["cause"])
    return {"samples": sample if sample is not None else len({r["question_id"] for r in runs}),
            "faults": overall.get("total", UNREPORTED), "stable": experiment.get("stable_controls", {}).get("unique_questions", UNREPORTED),
            "graded": bool(overall), "outcomes": outcomes, "grades": grades, "distribution": distribution,
            "normal": [_comparison(before.get("current_answer_match")),
                       _comparison(normal.get("after", {}).get("current_answer_match"))]}


def _dual(metrics, metrics_path):
    dual = metrics.get("experiment_b", {}).get("dual_source", {})
    cases = dual.get("cases") or {}
    if isinstance(cases, str):
        # Frozen manifests may store a checkout-relative pointer. Only read
        # the known companion file beside the explicitly supplied metrics.
        companion = Path(metrics_path).with_name("dual-source-cases.json")
        cases = _read(companion) if Path(cases).name == companion.name and companion.is_file() else {}
    return {"count": _comparison(dual.get("identical_old")), "cases": cases,
            "interventions": [_comparison(dual.get(key, {}).get("after", {}).get("current_answer_match"))
                              for key in ("index_rebuild_on_stale_index", "index_rebuild_on_missing_context",
                                          "manual_context_on_stale_index", "manual_context_on_missing_context")]}


def _stories(runs, questions, histories, passages, save_passage, investigations, dossiers, actions, accepted,
             dual, metrics):
    by_question = defaultdict(list)
    by_parent = defaultdict(list)
    by_run = defaultdict(list)
    for i, run in enumerate(runs):
        by_question[run["question_id"]].append(i)
        by_run[run["id"]].append(i)
        if run["parent"]:
            by_parent[run["source"], run["parent"]].append(i)
    action_children = defaultdict(list)
    for (source, record_id), action in actions.items():
        action_children[source, action["parent"]].append(record_id)
    agent_rows = [_investigation(item) for item in investigations.values()]
    agents_for_run = defaultdict(list)
    for i, agent in enumerate(agent_rows):
        for ref in by_run[agent.get("run_id")]:
            agents_for_run[ref].append(i)
    dossier_rows = defaultdict(list)
    for dossier in dossiers.values():
        dossier_rows[dossier.get("doc_id")].append(dossier)
    manual = metrics.get("experiment_b", {}).get("prompt_regression", {}).get("manual_review", {})

    def lineage(ref):
        run = runs[ref]
        source = run["source"]
        queue, linked_actions, linked_runs = [run["id"]], [], []
        for parent in queue:
            for action_id in action_children[source, parent]:
                if action_id not in queue:
                    queue.append(action_id)
                    linked_actions.append(actions[source, action_id])
            linked_runs.extend(by_parent[source, parent])
        return linked_actions, linked_runs

    def path(ref):
        run = runs[ref]
        linked_actions, linked_runs = lineage(ref)
        repair = accepted.get((run["source"], run["id"]))
        choices = RETEST_STAGES[run["stage"]]
        retest = next((i for stage in choices for i in linked_runs if runs[i]["stage"] == stage), None)
        return {"fault": ref, "retest": retest, "repair": repair, "actions": linked_actions,
                "investigations": agents_for_run[ref],
                "rollback": next((i for i in linked_runs if runs[i]["stage"] == "rollback"), None)}

    def controls(fault_ref):
        _, linked = lineage(fault_ref)
        grouped = defaultdict(dict)
        for ref in linked:
            run = runs[ref]
            if run["stage"] in ("control_before", "control_after"):
                grouped[run["parent"], run["question_id"]][run["stage"]] = ref
        return [[pair["control_before"], pair["control_after"]] for pair in grouped.values()
                if "control_before" in pair and "control_after" in pair]

    stories = []
    pair_questions = set(dual["cases"])
    for qid, refs in by_question.items():
        question = questions[qid]
        doc_dossiers = dossier_rows[question.get("doc_id")]
        incidents = {}
        for dossier in doc_dossiers:
            for item in dossier.get("incidents", []):
                incidents[item["incident_id"]] = _incident(item)
        # The independently scored pair identifies its original cohort.
        case = dual["cases"].get(qid, {})
        case_refs = {}
        for stage, item in case.items():
            run_id = item if isinstance(item, str) else item.get("run_id")
            candidates = [i for i in by_run[run_id] if runs[i]["question_id"] == qid]
            if candidates:
                case_refs[stage] = candidates[0]
        preferred_source = runs[case_refs["index_fault"]]["source"] if "index_fault" in case_refs else None
        variants = defaultdict(list)
        for ref in refs:
            stage = runs[ref]["stage"]
            if stage in FAULT_STAGES:
                variants[stage].append(ref)
        scenarios = {}
        for stage, choices in variants.items():
            review = manual.get(qid, {}) if stage == "generation_fault" else {}
            reviewed = (review.get("generation_fault") or {}).get("run_id")
            candidates = [path(ref) for ref in choices]

            def rank(candidate):
                run = runs[candidate["fault"]]
                replay = candidate["retest"]
                return (review.get("before") == "old" and review.get("after") == "current" and run["id"] == reviewed,
                        run["cause"] == FAULT_STAGES[stage],
                        candidate["fault"] == case_refs.get(stage) or
                        (preferred_source is not None and run["source"] == preferred_source),
                        any(agent_rows[i].get("applied") for i in candidate["investigations"]),
                        replay is not None and run["answer"] != runs[replay]["answer"],
                        replay is not None)

            scenario = max(candidates, key=rank)
            origin = runs[scenario["fault"]]
            source = origin["source"]
            ancestry = [i for i in refs if runs[i]["source"] == source and runs[i]["stage"] == "index_fault"]
            control_ref = scenario["fault"]
            scenario["controls"] = controls(control_ref)
            if not scenario["controls"] and ancestry:
                control_ref = ancestry[0]
                scenario["controls"] = controls(control_ref)
            scenario["control_origin"] = control_ref if scenario["controls"] else None
            if reviewed == origin["id"] and review.get("before") == "old":
                scenario["manual"] = _pick(review, ("before", "after", "manual_assessment"))

            if stage == "index_fault":
                pair_source = preferred_source if preferred_source is not None else source
                for i in refs:
                    if runs[i]["source"] == pair_source and runs[i]["stage"] in PAIR_STAGES:
                        case_refs.setdefault(runs[i]["stage"], i)
            scenarios[stage] = scenario

        versions = histories.get(qid, {})
        index = scenarios.get("index_fault")
        source = runs[index["fault"]]["source"] if index else None
        revision_refs = versions.get(source) or max(versions.values(), key=len, default=[])
        if len(revision_refs) < 2:
            revisions = {}
            for dossier in doc_dossiers:
                for change in dossier.get("changes", []):
                    for key in ("before", "after"):
                        item = change.get(key) or {}
                        if item.get("id") and item.get("snapshot_date") and (
                            not question.get("as_of") or item["snapshot_date"] <= question["as_of"]
                        ):
                            revisions[item["id"]] = item
            if revisions:
                revision_refs = [save_passage(p, full=True) for p in sorted(
                    revisions.values(), key=lambda p: p["snapshot_date"])]
        diff = None
        if len(revision_refs) >= 2:
            before, after = revision_refs[-2:]
            diff = _diff(passages[before]["text"], passages[after]["text"])
        story = {
            **question, "revisions": revision_refs, "diff": diff, "scenarios": scenarios, "dual": case_refs,
            "requests": refs, "dossiers": [item["dossier_id"] for item in doc_dossiers],
            "incidents": list(incidents.values()),
        }
        stories.append(story)

    def completeness(story):
        scenarios = story["scenarios"]
        repaired = sum(s["retest"] is not None and runs[s["fault"]]["answer"] != runs[s["retest"]]["answer"]
                       for s in scenarios.values())
        agent = any(s["investigations"] for s in scenarios.values())
        rollback = any(s["rollback"] is not None for s in scenarios.values())
        controls_found = any(s["controls"] for s in scenarios.values())
        reviewed = any(s.get("manual", {}).get("after") == "current" for s in scenarios.values())
        return (bool(scenarios), agent and controls_found and rollback, reviewed,
                bool(story["id"] in pair_questions and repaired and (agent or story["dossiers"])),
                agent and controls_found, len(scenarios), rollback, repaired, bool(story["dual"]))

    return sorted(stories, key=completeness, reverse=True), agent_rows


def _share_run_fields(runs):
    """Intern repeated evidence without changing its values or skipping requests."""
    shared = {}
    for field in ("index", "verification", "candidates", "model", "answer", "citations",
                  "resolved", "unresolved", "baseline", "cause", "prompt_version", "injection"):
        entries, positions = [], {}
        for run in runs:
            entry = run.pop(field)
            if entry is None:
                continue
            key = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
            if key not in positions:
                positions[key] = len(entries)
                entries.append(entry)
            run[field] = positions[key]
        shared[field] = entries
    return shared


def write_report(databases, output, *, retrieval_summary=None, metrics=None, dossiers_dir=None, triage_dir=None):
    databases = list(map(Path, databases))
    output = Path(output)
    if any(output.resolve() == Path(source).resolve()
           for source in [*databases, metrics, retrieval_summary] if source is not None):
        raise ValueError("Report output must differ from its input files")
    runs, questions, histories, passages, save_passage, investigations, dossiers, actions, accepted = _read_traces(databases)
    investigations.update(_optional_records(triage_dir, "investigation_id"))
    dossiers.update(_optional_records(dossiers_dir, "dossier_id"))
    frozen = _read(metrics)
    dual = _dual(frozen, metrics)
    stories, agents = _stories(runs, questions, histories, passages, save_passage, investigations, dossiers,
                               actions, accepted, dual, frozen)
    retrieval = _read(retrieval_summary) if retrieval_summary else frozen.get("experiment_a", {})
    settings = [_pick(row, RETRIEVAL_FIELDS) for row in retrieval.get("settings", [])]
    budget = retrieval.get("manifest", {}).get("budget_bytes", 256 * 1024**2)
    overview = _overview(frozen, runs)
    shared = _share_run_fields(runs)
    data = {
        "stories": stories, "runs": runs, "shared": shared, "passages": passages, "investigations": agents,
        "sources": [path.parent.name for path in databases], "overview": overview,
        "dual": {"count": dual["count"], "interventions": dual["interventions"], "questions": list(dual["cases"])},
        "retrieval": settings, "budget": budget / 1024**2,
        "commit": frozen.get("commit"), "offline": frozen.get("mode") == "offline_simulation",
    }
    # HTML parses the data element as raw text. Escape delimiters before embedding it.
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).translate(
        str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026",
                       "\u2028": r"\u2028", "\u2029": r"\u2029"}))
    output.parent.mkdir(parents=True, exist_ok=True)
    csp = ("default-src 'none'; base-uri 'none'; form-action 'none'; "
           f"script-src '{_csp_hash(SCRIPT)}'; style-src '{_csp_hash(STYLE)}'")
    output.write_text(PAGE.replace("<!--CSP-->", csp).replace("<!--STYLE-->", STYLE)
                      .replace("<!--SCRIPT-->", SCRIPT).replace("<!--DATA-->", serialized), encoding="utf-8")
    return {"output": str(output), "runs": len(runs), "stories": len(stories),
            "paired_cases": len(dual["cases"]), "investigations": len(investigations), "dossiers": len(dossiers),
            "retrieval_settings": len(settings)}


def _csp_hash(content):
    return "sha256-" + b64encode(sha256(content.encode("utf-8")).digest()).decode("ascii")


RETRIEVAL_FIELDS = (
    "method", "dtype", "overlap", "rows", "query_batch", "block_size", "status", "peak_allocated_bytes",
    "estimated_minimum_cuda_bytes", "queries_per_second", "p95_batch_ms", "phase_median_ms",
)


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="<!--CSP-->">
<title>ChronoTrace | 过程演练</title>
<style><!--STYLE--></style>
</head>
<body>
<header class="app"><div class="app-inner">
<a class="brand" href="#walkthrough" aria-label="ChronoTrace 过程演练">ChronoTrace</a>
<nav id="tabs" role="tablist" aria-label="报告视图"></nav>
<span class="muted mono source-label" id="source"></span>
</div></header>
<main>
<noscript>请启用 JavaScript 查看这个离线报告。</noscript>
<section id="walkthrough" role="tabpanel"></section>
<section id="overview" role="tabpanel" hidden></section>
<section id="dual" role="tabpanel" hidden></section>
<section id="gpu" role="tabpanel" hidden></section>
<section id="explorer" role="tabpanel" hidden></section>
</main>
<script id="report-data" type="application/json"><!--DATA--></script>
<script><!--SCRIPT--></script>
</body>
</html>
"""


STYLE = """
:root {
  color-scheme: light;
  --canvas: #f7f8fa; --white: #ffffff; --line: #e4e7ec; --ink: #111827;
  --muted: #667085; --slate: #0f172a; --focus: #2563eb;
  --pass: #067647; --pass-bg: #ecfdf3; --fault: #b42318; --fault-bg: #fef3f2;
  --review: #b54708; --review-bg: #fffaeb; --info: #344054; --info-bg: #f2f4f7;
  --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  font-variant-numeric: tabular-nums;
}
* { box-sizing: border-box }
[hidden] { display: none !important }
body { margin: 0; background: var(--canvas); color: var(--ink) }
button, input { font: inherit; color: inherit }
button { cursor: pointer }
button:disabled { cursor: default; opacity: .46 }
a { color: var(--slate); text-decoration: none }
:focus-visible { outline: 2px solid var(--focus); outline-offset: 3px }
.app { background: white; border-bottom: 1px solid var(--line) }
.app-inner { min-height: 57px; padding: 0 24px; display: flex; align-items: stretch; gap: 26px }
.brand { font-weight: 720; letter-spacing: -.045em; font-size: 19px; align-self: center; white-space: nowrap }
#tabs { display: flex; gap: 18px; overflow: auto }
#tabs button { border: 0; border-bottom: 2px solid transparent; background: none; padding: 0 3px; color: var(--muted); white-space: nowrap; font-size: 13px }
#tabs button[aria-selected=true] { color: var(--slate); border-bottom-color: var(--slate); font-weight: 650 }
.source-label { align-self: center; margin-left: auto; white-space: nowrap }
main { margin: 0 auto; width: min(100% - 48px, 1232px); padding: 32px 0 72px }
h1, h2, h3, p { margin: 0 }
h1 { font-size: clamp(22px, 3.4vw, 30px); letter-spacing: -.04em; line-height: 1.2; font-weight: 690 }
h2 { font-size: 21px; letter-spacing: -.025em; line-height: 1.25; font-weight: 680 }
h3 { font-size: 15px; font-weight: 650 }
p, li, td, dd, pre { overflow-wrap: anywhere }
p + p { margin-top: 7px }
small, .muted { color: var(--muted); font-size: 13px }
.mono, code, pre, .num, progress, .diff { font-family: var(--mono); font-variant-numeric: tabular-nums }
.mono, code { overflow-wrap: anywhere; font-size: .88em }
.heading { display: flex; align-items: baseline; gap: 14px; margin-bottom: 19px }
.workspace { background: white; border: 1px solid var(--line); border-radius: 12px; min-width: 0 }
.topline, .bar { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px; padding: 13px 18px }
.topline { border-bottom: 1px solid var(--line) }
.bar { border-top: 1px solid var(--line) }
.group { display: flex; align-items: center; flex-wrap: wrap; gap: 8px }
.group-label { font-weight: 620; font-size: 13px; margin-right: 3px }
.button, .picker > summary, .field { padding: 6px 10px; border: 1px solid var(--line); border-radius: 6px; background: white; font-size: 13px }
.button:hover:enabled, .picker > summary:hover, .list-button:hover { background: var(--canvas) }
.button.primary { border-color: var(--slate); background: var(--slate); color: white }
.button.primary:hover:enabled { background: #28364a }
.button.ghost { border-color: transparent; color: var(--muted) }
.button.pill { border-radius: 999px }
.button[aria-pressed=true].pill { border-color: #9aa6ba; color: var(--slate); background: #eef2f7; font-weight: 650 }
.picker { position: relative; width: min(460px, 100%); margin: 0 }
.picker > summary { display: flex; justify-content: space-between; align-items: center; gap: 10px; cursor: pointer; list-style: none; }
.picker > summary::-webkit-details-marker { display: none }
.picker > summary::after { content: "⌄"; color: var(--muted); font-size: 15px }
.picker-label { text-overflow: ellipsis; overflow: hidden; white-space: nowrap; font-weight: 620 }
.menu { z-index: 3; position: absolute; left: 0; top: calc(100% + 6px); width: min(520px, 82vw); border: 1px solid var(--line); border-radius: 8px; background: white; padding: 8px }
.menu .field { width: 100%; margin-bottom: 5px }
.options { max-height: 286px; overflow-y: auto }
.list-button { display: block; width: 100%; border: 0; background: white; text-align: left; padding: 7px 8px; border-radius: 5px; font-size: 13px }
.list-button span { display: block }
.list-button[aria-pressed=true] { background: #eef2f7 }
.stepper { padding: 0 18px; display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); border-bottom: 1px solid var(--line) }
.stepper button { border: 0; border-bottom: 2px solid transparent; background: white; display: flex; align-items: center; gap: 7px; padding: 11px 6px; min-height: 51px; text-align: left; color: var(--muted); font-size: 13px }
.stepper button[aria-current=step] { color: var(--ink); border-bottom-color: var(--focus); font-weight: 670 }
.stepper .position { width: 23px; height: 23px; flex: 0 0 23px; border-radius: 50%; border: 1px solid var(--line); display: grid; place-items: center; font-size: 11px }
.stepper button[aria-current=step] .position { background: #eff6ff; border-color: #bfdbfe; color: #1d4ed8 }
.stage { padding: clamp(16px, 3vw, 29px); min-height: 350px }
.stage-heading { display: flex; align-items: baseline; flex-wrap: wrap; gap: 9px 13px; margin-bottom: 18px }
.split, .chain, .charts { display: grid; gap: 12px }
.split, .charts { grid-template-columns: repeat(2, minmax(0, 1fr)) }
.chain { grid-template-columns: repeat(4, minmax(0, 1fr)); margin-bottom: 18px }
.evidence { min-width: 0; border: 1px solid var(--line); border-radius: 8px; padding: 14px; background: white }
.evidence.first { border-color: var(--fault); outline: 1px solid var(--fault); outline-offset: -1px }
.evidence > h3 { margin-bottom: 8px }
.evidence .answer { font-size: 17px; font-weight: 540; margin: 9px 0 }
.badge { display: inline-block; background: var(--info-bg); color: var(--info); border-radius: 999px; padding: 2px 7px; font-size: 10px; font-weight: 700; line-height: 1.4; white-space: nowrap }
.badge.pass { color: var(--pass); background: var(--pass-bg) }
.badge.fault { color: var(--fault); background: var(--fault-bg) }
.badge.review { color: var(--review); background: var(--review-bg) }
.strip { display: flex; align-items: baseline; flex-wrap: wrap; gap: 7px 10px; border: 1px solid var(--line); border-radius: 7px; padding: 10px 12px; margin: 14px 0 0; background: var(--canvas); font-size: 13px }
.stack > * + * { margin-top: 13px }
details.disclosure { border: 1px solid var(--line); border-radius: 7px; padding: 8px 10px; margin-top: 10px; font-size: 13px; background: white }
details.disclosure > summary { cursor: pointer; color: var(--slate); font-weight: 620 }
details.disclosure > :not(summary) { margin-top: 8px }
pre, .diff { white-space: pre-wrap; font-size: 12px; word-break: break-word; margin: 8px 0 0 }
.diff { padding: 12px; border: 1px solid var(--line); border-radius: 7px }
del { background: #fee4e2; color: var(--fault) }
ins { background: #dcfae6; color: var(--pass); text-decoration: none }
.ids { margin: 7px 0 0; padding-left: 17px }
.meta { margin: 5px 0; font-size: 13px }
.timeline { margin: 12px 0 0 5px; padding-left: 17px; list-style: none; border-left: 1px solid var(--line) }
.timeline li { position: relative; padding: 0 0 12px 4px }
.timeline li::before { content: ""; position: absolute; left: -22px; top: 8px; border: 2px solid white; background: #7b8ba1; width: 8px; height: 8px; border-radius: 50% }
.timeline li:last-child { padding-bottom: 1px }
.timeline .disclosure { margin-top: 4px }
.table { overflow: auto }
table { border-collapse: collapse; width: 100%; text-align: left; font-size: 13px }
td, th { padding: 9px 10px; border-bottom: 1px solid var(--line); vertical-align: top }
thead th { color: var(--muted); background: var(--canvas); font-weight: 620; white-space: nowrap }
tbody th { font-weight: 600 }
.metrics { display: grid; grid-template-columns: repeat(4, 1fr); padding: 14px 0; border-bottom: 1px solid var(--line); margin-bottom: 20px }
.metrics > div { border-right: 1px solid var(--line); padding: 1px 18px }
.metrics > div:first-child { padding-left: 0 }
.metrics > div:last-child { border: 0 }
.metrics strong { font-size: 23px; display: block; font-weight: 650 }
.progress-row { display: grid; grid-template-columns: minmax(0, 1fr) minmax(55px, 100px) 3em; gap: 9px; align-items: center; padding: 6px 0; font-size: 13px }
progress { width: 100%; height: 8px; accent-color: var(--focus) }
figure { margin: 0 }
svg.chart { width: 100%; height: auto; display: block; font: 11px var(--mono); fill: var(--muted) }
.legend { display: flex; align-items: center; gap: 12px; font-size: 11px; margin: 6px 0 0 }
.legend span::before { content: ""; display: inline-block; width: 8px; height: 8px; margin-right: 4px; border-radius: 2px; background: #28364a }
.legend span:nth-child(2)::before { background: #637998 }
.legend span:nth-child(3)::before { background: #a8b6cc }
.link { padding: 0; border: 0; background: transparent; color: #2251a5; text-align: left; font-size: 13px }
.link:hover { text-decoration: underline }
@media (max-width: 930px) {
  .app-inner { gap: 17px }
  #tabs { gap: 12px }
  .source-label { display: none }
  .chain { grid-template-columns: repeat(2, minmax(0, 1fr)) }
}
@media (max-width: 640px) {
  main { width: calc(100% - 24px); padding: 18px 0 40px }
  .app-inner { padding: 0 12px; gap: 13px }
  .brand { font-size: 16px }
  .stepper { grid-template-columns: repeat(3, minmax(0, 1fr)); padding: 0 10px }
  .stepper button { min-height: 42px; padding: 6px 2px; gap: 4px; font-size: 12px }
  .topline, .bar { padding: 10px }
  .split, .charts { grid-template-columns: minmax(0, 1fr) }
  .metrics > div { padding: 0 5px }
  .metrics strong { font-size: 16px }
}
"""


SCRIPT = """
"use strict";
const get = id => document.getElementById(id);
const data = JSON.parse(get("report-data").textContent);
const missing = "未记录";
const value = item => item == null || item === "" ? missing : String(item);
const fmt = item => Number.isFinite(item) ? item.toLocaleString("en-US", {maximumFractionDigits: 2}) : "—";
const rows = data.runs;
for (const [field, entries] of Object.entries(data.shared)) {
  for (const run of rows) if (run[field] != null) run[field] = entries[run[field]];
}
const stories = new Map(data.stories.map(item => [item.id, item]));
const faultLabels = {
  index_fault: "故障一 · 旧索引", context_fault: "故障二 · 上下文丢段", generation_fault: "故障三 · 生成冲突"
};
const stepLabels = ["故障爆发", "四阶段排查", "根因与对照", "调查与处置", "修复与复测", "对照与回滚"];
const causeLabels = {
  stale_index: "旧索引", retrieval_miss: "检索漏召", context_omission: "上下文丢段",
  generation_conflict: "生成冲突", no_version_fault_detected: "未发现版本故障",
  insufficient_evidence: "证据不足"
};
const diagnoses = {
  stale_index: "适用段落在版本目录中，当前索引缺少该条款。从这份索引检索时，候选和上下文只能沿用更早的条款。",
  retrieval_miss: "索引已有适用段落，但它未进入 Top-k 候选。",
  context_omission: "适用段落已入索引，也进入 Top-k。上下文选择时丢掉了这段证据。",
  generation_conflict: "新版条款已送入模型。诊断从数字冲突或保存的逐声明支持分识别旧事实。",
  insufficient_evidence: "记录缺少定位根因所需的阶段字段。",
  no_version_fault_detected: "这次阶段诊断没有确认版本故障。"
};
const outputLabels = {
  no_output_anomaly: "未发现末端异常",
  missing_or_abstained_answer: "回答为空或拒答", unresolved_citation: "引用无法解析", missing_citation: "缺少引用"
};
const sources = ["walkthrough", "overview", "dual", "gpu", "explorer"];
const initialized = new Set();
const tabButtons = new Map();
const scenarioKeys = Object.keys(faultLabels);
const at = ref => ref == null ? undefined : rows[ref];
const passage = ref => data.passages[ref];
const textOf = run => stories.get(run.question_id)?.text || run.question_id;
const sourceOf = run => data.sources[run.source];

function el(tag, parent, content, classes) {
  const node = document.createElement(tag);
  if (content != null) node.textContent = String(content);
  if (classes) node.className = classes;
  if (parent) parent.append(node);
  return node;
}
function button(parent, label, handler, classes = "button") {
  const item = el("button", parent, label, classes);
  item.type = "button";
  item.addEventListener("click", handler);
  return item;
}
function heading(parent, title, secondary) {
  const row = el("div", parent, null, "heading");
  el("h1", row, title);
  if (secondary) el("span", row, secondary, "muted");
}
function badge(parent, state, caption) {
  el("span", parent, caption || state.toUpperCase(), "badge " + state);
}
function stateOf(run) {
  if (!run) return "info";
  if (run.first) return "fault";
  if (run.cause === "insufficient_evidence") return "review";
  const check = run.verification?.status || run.status;
  return check === "pass" ? "pass" : check === "fail" ? "fault" : check === "review" ? "review" : "info";
}
function checkState(run, parent) {
  const check = run?.verification?.status || run?.status;
  badge(parent, stateOf(run), undefined);
  if (check) el("span", parent, (run.verification ? (data.offline ? "模拟核验" : "MiniCheck") : "事实检查") +
                " · " + check, "muted");
}
function disclose(parent, title) {
  const box = el("details", parent, null, "disclosure");
  el("summary", box, title);
  return box;
}
function note(parent, message) { el("p", parent, message, "muted"); }
function strip(parent, title, message, state) {
  const line = el("div", parent, null, "strip");
  if (state) badge(line, state);
  el("strong", line, title);
  el("span", line, message);
}
function table(parent, headings, values, numeric = []) {
  const t = el("table", el("div", parent, null, "table"));
  const head = el("tr", el("thead", t));
  headings.forEach(item => el("th", head, item).scope = "col");
  const body = el("tbody", t);
  for (const cells of values) {
    const row = el("tr", body);
    cells.forEach((cell, i) => {
      const td = el(i ? "td" : "th", row, null, numeric.includes(i) ? "mono" : "");
      if (!i) td.scope = "row";
      if (cell instanceof Node) td.append(cell);
      else td.textContent = value(cell);
    });
  }
}
function picker(parent, label, options, selected, onChange) {
  const menu = el("details", parent, null, "picker");
  const summary = el("summary", menu);
  summary.setAttribute("aria-label", label);
  const caption = el("span", summary, null, "picker-label");
  const drop = el("div", menu, null, "menu");
  const search = el("input", drop, null, "field");
  search.type = "search";
  search.placeholder = "搜索" + label;
  search.setAttribute("aria-label", search.placeholder);
  const list = el("div", drop, null, "options");
  const normalize = input => (input || "").toLowerCase();
  function render() {
    list.replaceChildren();
    const term = normalize(search.value.trim());
    const matching = options.filter(option => normalize(option.label + " " + (option.meta || "")).includes(term));
    if (!matching.length) note(list, "无匹配项");
    for (const option of matching) {
      const row = button(list, "", () => {
        menu.open = false;
        search.value = "";
        update(option.id);
        onChange(option.id);
        summary.focus();
      }, "list-button");
      row.setAttribute("aria-pressed", String(selected === option.id));
      el("span", row, option.label);
      if (option.meta) el("span", row, option.meta, "muted mono");
    }
  }
  function update(id) {
    selected = id;
    caption.textContent = options.find(option => option.id === id)?.label || label;
    summary.title = caption.textContent;
    render();
  }
  search.addEventListener("input", render);
  menu.addEventListener("toggle", () => { if (menu.open) search.focus(); });
  menu.addEventListener("keydown", event => {
    if (event.key === "Escape" && menu.open) {
      menu.open = false;
      summary.focus();
    }
  });
  update(selected);
  return {menu, update};
}
document.addEventListener("click", event => {
  for (const open of document.querySelectorAll(".picker[open]")) if (!open.contains(event.target)) open.open = false;
});
function showTab(id, focus = false) {
  if (!sources.includes(id)) id = "walkthrough";
  for (const key of sources) {
    get(key).hidden = key !== id;
    const item = tabButtons.get(key);
    item.setAttribute("aria-selected", String(key === id));
    item.tabIndex = key === id ? 0 : -1;
  }
  if (!initialized.has(id)) {
    initialized.add(id);
    views[id]();
  }
  if (id !== "walkthrough") stopPlayback();
  if (focus) tabButtons.get(id).focus();
}
function runLink(parent, ref, label = "查看请求") {
  if (at(ref)) button(parent, label, () => {
    showTab("explorer");
    explorerJump(ref);
  }, "link");
}
function card(parent, title, first = false) {
  const box = el("div", parent, null, first ? "evidence first" : "evidence");
  el("h3", box, title);
  return box;
}
function answer(parent, label, run, ref, badgeState = null) {
  const box = card(parent, label);
  if (!run) {
    note(box, "当前归档缺少这次回答。");
    return box;
  }
  const labels = el("div", box, null, "group");
  if (badgeState) badge(labels, badgeState);
  else checkState(run, labels);
  el("p", box, value(run.answer), "answer");
  if (run.citations?.length) el("p", box, "引用  " + run.citations.join(" · "), "meta mono");
  if (run.resolved?.length && run.resolved.join() !== run.citations?.join())
    el("p", box, "已解析  " + run.resolved.join(" · "), "meta mono");
  if (run.unresolved?.length) el("p", box, "未解析  " + run.unresolved.join(" · "), "meta mono");
  if (run.id) el("p", box, run.id, "muted mono");
  runLink(box, ref);
  return box;
}
function listPassages(parent, items, selected) {
  if (items == null) return note(parent, "未记录。");
  if (!items.length) return note(parent, "无段落。");
  for (const [ref, rank, score] of items) {
    const item = passage(ref);
    if (!item) continue;
    const label = [rank != null ? "#" + rank : null, item.id, score == null ? null : Number(score).toFixed(4)]
      .filter(item => item != null).join(" · ");
    const box = disclose(parent, label);
    box.querySelector("summary").classList.add("mono");
    if (item.id === selected) badge(box, "info", "适用段落");
    if (item.title) el("p", box, item.title, "muted");
    if (item.text) el("p", box, item.text);
  }
}
function support(parent, run) {
  const v = run.verification;
  if (!v) return;
  const container = el("div", parent, null, "stack");
  const title = el("div", container, null, "group");
  el("h3", title, data.offline ? "逐声明支持分（模拟）" : "MiniCheck · 逐声明支持分");
  badge(title, v.status === "pass" ? "pass" : v.status === "fail" ? "fault" : "review");
  if (Number.isFinite(v.support_threshold)) el("span", title, "阈值 " + v.support_threshold, "mono muted");
  for (const [index, claim] of (v.claims || []).entries()) {
    const row = el("div", container, null, "progress-row");
    el("span", row, claim);
    const score = v.support_scores?.[index];
    if (Number.isFinite(score)) {
      const bar = el("progress", row);
      bar.max = 1;
      bar.value = score;
      bar.setAttribute("aria-label", claim + " 支持分");
    } else el("span", row);
    el("span", row, Number.isFinite(score) ? score.toFixed(2) : "—", "mono");
  }
  if (v.evidence_passage_id) el("p", container, "核验原文  " + v.evidence_passage_id, "mono muted");
  if (v.requirements?.length || v.reasons?.length) {
    const box = disclose(container, "核验要求与判定依据");
    for (const line of [...v.requirements || [], ...v.reasons || []]) el("p", box, line);
  }
}
function revisions(parent, story) {
  if (!story?.diff?.length) return;
  const current = passage(story.revisions.at(-1));
  const before = passage(story.revisions.at(-2));
  const block = el("div", parent, null, "stack");
  el("h3", block, "新旧条款");
  el("p", block, before.id + " → " + current.id, "mono muted");
  const diff = el("div", block, null, "diff");
  for (const [op, old, recent] of story.diff) {
    if (op === "equal") diff.append(document.createTextNode(old));
    else {
      if (old) el("del", diff, old);
      if (recent) el("ins", diff, recent);
    }
  }
  const full = disclose(block, "查看新旧原文");
  for (const ref of story.revisions) {
    const p = passage(ref);
    el("h3", full, p.id, "mono");
    el("pre", full, p.text);
  }
}
function chain(parent, run, story) {
  const grid = el("div", parent, null, "chain");
  const indexData = run.index;
  const expected = indexData.expected_passage_id;
  const keys = ["index", "retrieval", "context", "generation"];
  const labels = ["索引快照", "Top-k 候选", "最终上下文", "回答与 MiniCheck"];
  const candidates = expected && run.candidates?.some(entry => passage(entry[0])?.id === expected);
  const context = expected && run.context?.some(ref => passage(ref)?.id === expected);
  const match = [indexData.expected_in_index, candidates, context, run.verification?.status === "pass"];
  const cards = keys.map((key, i) => {
    const first = run.first === key;
    const box = card(grid, (i + 1) + "  " + labels[i], first);
    badge(box, first ? "fault" : match[i] === true ? "pass" : "info");
    if (first) el("p", box, "最早出错环节", "meta");
    return box;
  });
  const [index, topk, final, output] = cards;
  el("p", index, value(indexData.version), "meta mono");
  if (indexData.indexed_count != null) el("p", index, indexData.indexed_count + " 个索引条目", "mono muted");
  if (expected) {
    el("p", index, expected, "meta mono");
    if (indexData.expected_in_index != null) note(index, indexData.expected_in_index ? "适用段落已入索引" : "缺少适用段落");
  }
  if (indexData.document_snapshot_ids.length || indexData.digest || indexData.rollback) {
    const refs = disclose(index, "目标文档快照及指纹");
    for (const id of indexData.document_snapshot_ids) el("p", refs, id, "mono");
    if (indexData.rollback) el("p", refs, "回滚  " + indexData.rollback, "mono");
    if (indexData.digest) el("p", refs, "SHA-256  " + indexData.digest, "mono");
  }
  listPassages(topk, run.candidates, expected);
  listPassages(final, run.context?.map(ref => [ref]), expected);
  el("p", output, value(run.answer), "meta");
  if (run.citations?.length) el("p", output, "引用  " + run.citations.join(" · "), "mono muted");
  if (run.prompt_version) el("p", output, run.prompt_version, "mono muted");
  if (run.missing?.length) strip(parent, "证据不足", run.missing.join(" · "), "review");
  const supplemental = el("div", parent, null, "stack");
  revisions(supplemental, story);
  support(supplemental, run);
}
function counterfactual(parent, story, original = false) {
  if (!["index_fix_index_fault", "index_fix_context_fault", "manual_context_index_fault",
        "manual_context_context_fault"].some(key => at(story?.dual[key])))
    return note(parent, "当前案例没有可用的双来源干预记录。");
  const result = (ref, faultRef) => {
    const node = el("div");
    const run = at(ref);
    if (!run) { note(node, "未记录"); return node; }
    const fault = at(faultRef);
    if (fault?.answer && run.answer) {
      const same = run.answer.trim() === fault.answer.trim();
      badge(node, same ? "review" : "info", same ? "回答保持原样" : "回答已变化");
    }
    el("p", node, value(run.answer));
    if (run.resolved?.length) el("p", node, run.resolved.join(" · "), "mono muted");
    runLink(node, ref);
    return node;
  };
  const pair = story.dual;
  const values = [];
  if (original) values.push(["原始故障", result(pair.index_fault), result(pair.context_fault)]);
  values.push(["只换回正确索引", result(pair.index_fix_index_fault, pair.index_fault),
               result(pair.index_fix_context_fault, pair.context_fault)],
              ["直接给新版段落", result(pair.manual_context_index_fault, pair.index_fault),
               result(pair.manual_context_context_fault, pair.context_fault)]);
  table(parent, ["执行的干预", "旧索引", "上下文丢段"], values);
  const run = at(pair.index_fault);
  if (run) note(parent, "干预批次  " + sourceOf(run));
}
function actionDetails(parent, action, label) {
  if (!action || !Object.keys(action).length) return;
  const fields = {id:"操作记录", index_version:"索引", parent_index_version:"原索引",
    rollback_index_version:"索引回滚指针", from_index:"回滚前索引", prompt_version:"提示词",
    from_prompt_version:"回滚前提示词", rollback_prompt_version:"提示词回滚指针",
    rollback_context:"上下文回滚指针", rollback_run_id:"原始请求", expected_passage:"适用段落",
    context:"恢复段落", repair_id:"修复记录", rollback_id:"回滚记录"};
  const box = disclose(parent, label + " · " + value(action.action || action.repair_action));
  for (const [key, title] of Object.entries(fields)) if (action[key] != null) {
    const line = el("p", box);
    el("span", line, title + "  ");
    el("code", line, Array.isArray(action[key]) ? action[key].join(" · ") : action[key]);
  }
}
function investigation(parent, scenario, story) {
  const incidents = new Map(story.incidents.map(item => [item.id, item]));
  const logs = scenario.investigations.map(i => data.investigations[i]);
  if (!logs.length) note(parent, "当前请求没有 Agent 调查记录。");
  for (const log of logs) {
    for (const item of log.related_incidents) incidents.set(item.id, item);
    const box = disclose(parent, (log.dry_run ? "只读预演" : "处置调查") + " · " + value(log.mode));
    box.open = logs.length === 1 || Boolean(log.applied);
    el("p", box, log.investigation_id, "mono muted");
    const timeline = el("ol", box, null, "timeline");
    for (const step of log.steps) {
      const item = el("li", timeline);
      const title = el("div", item, null, "group");
      el("code", title, step.tool);
      if (Number.isFinite(step.elapsed_ms)) el("span", title, fmt(step.elapsed_ms) + " ms", "muted mono");
      for (const [key, id] of Object.entries(step.input)) el("p", item, key + "  " + id, "mono muted");
      if (step.evidence_refs.length) {
        const details = disclose(item, "证据引用" + (step.reference_count ? " · " + step.reference_count : ""));
        const list = el("ul", details, null, "ids");
        for (const ref of step.evidence_refs) el("li", list, ref, "mono");
        if (step.reference_count > step.evidence_refs.length) note(details, "完整引用可按调查记录 ID 在 SQLite 中查看。");
      }
    }
    actionDetails(box, log.proposal, "Agent 提议");
    actionDetails(box, log.execution, "Agent 已执行");
    if (log.review_reason) note(box, log.review_reason);
  }
  if (incidents.size) {
    const section = el("div", parent, null, "stack");
    el("h3", section, "归并告警");
    table(section, ["事件", "关联请求", "触发变化", "建议操作"], [...incidents.values()].map(item => [
      item.id, item.count, Object.entries(item.trigger_change || {}).map(([key, val]) => key + "=" + val).join(" · "),
      item.suggested_action
    ]), [0, 1, 2, 3]);
  }
  for (const action of scenario.actions) actionDetails(parent, action, "回放批次操作");
  if (story.dossiers.length) {
    const items = disclose(parent, "文档档案记录");
    for (const id of story.dossiers) el("p", items, id, "mono");
  }
}
function verification(parent, scenario) {
  if (scenario.controls.length) {
    const origin = at(scenario.control_origin);
    if (origin) note(parent, "对照来源  " + sourceOf(origin) + " · " + (faultLabels[origin.stage] || origin.stage));
    for (const [beforeRef, afterRef] of scenario.controls) {
      const before = at(beforeRef), after = at(afterRef);
      el("h3", parent, textOf(before));
      const grid = el("div", parent, null, "split");
      answer(grid, "稳定对照 · 修复前", before, beforeRef);
      answer(grid, "稳定对照 · 修复后", after, afterRef);
      const same = before.answer?.trim() === after.answer?.trim();
      const passed = same && Boolean(before.answer?.trim());
      strip(parent, "回答对照", passed ? "修复前后所记录的回答一致。" : "修复前后回答不同，需复核。",
            passed ? "pass" : "review");
    }
  } else note(parent, "当前批次未记录成对的稳定对照。");
  const original = at(scenario.fault), rolled = at(scenario.rollback);
  if (rolled) {
    el("h3", parent, "撤销修复后复测");
    const grid = el("div", parent, null, "split");
    const from = answer(grid, "原始故障", original, scenario.fault);
    const to = answer(grid, "回滚后回答", rolled, scenario.rollback);
    el("p", from, "索引  " + value(original.index.version), "mono muted");
    el("p", to, "索引  " + value(rolled.index.version), "mono muted");
    const same = original.answer === rolled.answer && original.index.version === rolled.index.version &&
      JSON.stringify(original.citations) === JSON.stringify(rolled.citations);
    strip(parent, "回滚审计", same ? "索引、回答和引用与原故障记录一致。" : "回滚已记录。索引、回答或引用存在差异。",
          same ? "pass" : "review");
  } else {
    const rollback = scenario.actions.find(action => action.kind === "rollback");
    if (rollback) {
      strip(parent, "已记录回滚操作", "归档包含恢复后的复测，缺少撤销该操作后重现故障的请求。", "info");
      actionDetails(parent, rollback, "回滚指针");
    } else note(parent, "当前故障未记录撤销修复后的复测。");
  }
}
function renderStage(parent, story, scenario, step) {
  parent.replaceChildren();
  const title = el("div", parent, null, "stage-heading");
  el("span", title, String(step + 1).padStart(2, "0") + " / 06", "mono muted");
  el("h2", title, stepLabels[step]);
  if (!scenario) return note(parent, "请选择有故障记录的案例。");
  const run = at(scenario.fault);
  el("span", title, sourceOf(run), "mono muted");
  const body = el("div", parent, null, "stack");
  if (step === 0) {
    const grid = el("div", body, null, "split");
    const q = card(grid, "用户问题");
    el("p", q, value(story.text), "answer");
    el("p", q, "生效日期  " + value(story.as_of), "mono muted");
    if (story.doc_id) el("p", q, "文档  " + story.doc_id, "mono muted");
    const rendered = answer(grid, "故障运行回答", run, scenario.fault);
    if (run.injection === "simulated_output_replacement" || run.injection === "simulated")
      note(rendered, "此记录使用模拟旧答案替换。");
    if (run.injection === "prompt_regression" || run.injection === "prompt-regression")
      note(rendered, "此记录保存退化提示词下的模型实际输出。");
    strip(body, "仅看最终输出基线", (outputLabels[run.baseline] || value(run.baseline)) +
          "。这项检查只看回答与引用状态，未检查索引、候选或最终上下文。", "info");
  } else if (step === 1) chain(body, run, story);
  else if (step === 2) {
    strip(body, causeLabels[run.cause] || value(run.cause), diagnoses[run.cause] || "归档缺少根因判定。", stateOf(run));
    const expected = run.index.expected_passage_id;
    if (expected) el("p", body, "适用段落  " + expected, "mono");
    if (scenario.manual) note(body, scenario.manual.manual_assessment);
    counterfactual(body, story);
  } else if (step === 3) investigation(body, scenario, story);
  else if (step === 4) {
    const retest = at(scenario.retest);
    const repair = scenario.repair;
    const grid = el("div", body, null, "split");
    answer(grid, "修复前", run, scenario.fault);
    if (retest) {
      answer(grid, "修复后 · 重新生成", retest, scenario.retest);
      const parent = scenario.actions.find(action => action.id === retest.parent);
      if (parent) actionDetails(body, parent, "本次复测关联操作");
      support(body, retest);
    } else {
      const outcome = repair?.attempts?.length && {...repair, status:repair.final_status};
      answer(grid, "自动修复后", outcome || null);
    }
    if (scenario.manual) strip(body, "人工复核", scenario.manual.manual_assessment,
                               scenario.manual.after === "current" ? "pass" : "review");
    if (repair) {
      const box = disclose(body, "自动修复闭环 · " + value(repair.final_status));
      el("p", box, repair.id, "mono muted");
      el("p", box, value(repair.answer));
      if (repair.citations?.length) el("p", box, repair.citations.join(" · "), "mono");
      if (repair.attempts?.length) table(box, ["尝试", "操作", "回答", "验收"], repair.attempts.map(item =>
        [item.attempt, item.repair_action, item.answer, item.status]), [0, 1, 3]);
    }
  } else verification(body, scenario);
}

let playback = null;
let playButton;
function stopPlayback() {
  if (playback != null) clearInterval(playback);
  playback = null;
  if (playButton) playButton.textContent = "自动演示";
}
function walkthrough() {
  const root = get("walkthrough");
  const available = data.stories.filter(item => Object.keys(item.scenarios).length);
  heading(root, "过程演练", "Walkthrough");
  if (!available.length) {
    note(root, "当前数据库没有可演练的故障案例。");
    return;
  }
  const preferred = data.offline ? "context_fault" : "index_fault";
  let story = available[0];
  const initialScenario = () => story.scenarios[preferred] ? preferred : scenarioKeys.find(key => story.scenarios[key]);
  let scene = initialScenario();
  let step = 0;
  const box = el("div", root, null, "workspace");
  const top = el("div", box, null, "topline");
  const options = available.map(item => ({id:item.id, label:item.text || item.id, meta:item.id + " · " + value(item.as_of)}));
  picker(top, "精选案例", options, story.id, id => {
    story = stories.get(id);
    scene = initialScenario();
    stopPlayback();
    move(0);
  });
  const modes = el("div", top, null, "group");
  const modeButtons = scenarioKeys.map(key => button(modes, faultLabels[key], () => {
    scene = key;
    stopPlayback();
    move(0);
  }, "button pill"));
  const track = el("div", box, null, "stepper");
  track.setAttribute("aria-label", "演练步骤");
  const steps = stepLabels.map((name, i) => {
    const tab = button(track, null, () => { stopPlayback(); move(i); }, "");
    el("span", tab, i + 1, "position mono");
    el("span", tab, name);
    return tab;
  });
  const stage = el("article", box, null, "stage");
  stage.setAttribute("aria-live", "polite");
  const lower = el("div", box, null, "bar");
  const left = el("div", lower, null, "group");
  const previous = button(left, "← 上一步", () => { stopPlayback(); move(step - 1); });
  const next = button(left, "下一步 →", () => { stopPlayback(); move(step + 1); }, "button primary");
  const right = el("div", lower, null, "group");
  playButton = button(right, "自动演示", () => {
    if (playback != null) return stopPlayback();
    if (step === 5) move(0);
    playButton.textContent = "暂停演示";
    playback = setInterval(() => {
      move(step + 1);
      if (step === 5) stopPlayback();
    }, 2600);
  });
  button(right, "重置", () => { stopPlayback(); move(0); }, "button ghost");

  function move(position) {
    step = Math.min(5, Math.max(0, position));
    steps.forEach((item, i) => {
      if (step === i) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    });
    scenarioKeys.forEach((key, i) => {
      modeButtons[i].disabled = !story.scenarios[key];
      modeButtons[i].setAttribute("aria-pressed", String(scene === key));
    });
    renderStage(stage, story, story.scenarios[scene], step);
    previous.disabled = step === 0;
    next.disabled = step === 5;
  }
  document.addEventListener("keydown", event => {
    if (root.hidden || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey ||
        event.target.closest?.("input, textarea, [contenteditable], #tabs, .picker") ||
        !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    stopPlayback();
    move(step + (event.key === "ArrowLeft" ? -1 : 1));
  });
  move(0);
}
function overview() {
  const root = get("overview");
  heading(root, "实验总览", "Overview");
  const box = el("div", el("div", root, null, "workspace"), null, "stage stack");
  const o = data.overview;
  const metrics = el("div", box, null, "metrics");
  for (const [label, count] of [["评测样本", o.samples], ["回放记录", rows.length],
                               ["模拟故障", o.faults], ["稳定对照题", o.stable]]) {
    const item = el("div", metrics);
    el("span", item, label, "muted");
    el("strong", item, Number.isFinite(count) ? fmt(count) : count, "mono");
  }
  if (o.graded) {
    el("h3", box, "诊断对照");
    table(box, ["故障组", "末端异常", "末端根因命中", "缺索引成员", "缺候选", "结构＋数字",
                data.offline ? "结构＋模拟支持分" : "结构＋MiniCheck"], o.grades, [1,2,3,4,5,6]);
    note(box, "缺字段列统计返回「证据不足」的请求。");
    el("h3", box, "处置与复测");
    table(box, ["处置", "错误恢复", "保持正确", "旧答案重现"], o.outcomes, [1,2,3]);
    if (o.normal[0] !== missing) el("p", box, "常规问答新版答案匹配  " + o.normal.join(" → "), "mono");
  } else note(box, "未提供独立评测指标。");
  el("h3", box, "已记录的诊断结论");
  table(box, ["结论", "次数"], Object.entries(o.distribution).sort((a,b) => b[1]-a[1])
    .map(([cause,count]) => [causeLabels[cause] || cause, fmt(count)]), [1]);
}
function dual() {
  const root = get("dual");
  heading(root, "双来源对照", "Dual Source");
  const workspace = el("div", root, null, "workspace");
  const filtered = data.stories.filter(item => Object.keys(item.dual).some(key => key.startsWith("manual_context")));
  const paired = new Set(data.dual.questions);
  const options = (paired.size ? filtered.filter(item => paired.has(item.id)) : filtered)
    .map(item => ({id:item.id, label:item.text || item.id, meta:item.id}));
  const top = el("div", workspace, null, "topline");
  const body = el("div", workspace, null, "stage stack");
  const evidence = el("div", body, null, "stack");
  if (!options.length) {
    note(top, "未记录可用的成对干预。");
    return;
  }
  function render(id) {
    evidence.replaceChildren();
    counterfactual(evidence, stories.get(id), true);
  }
  picker(top, "对照案例", options, options[0].id, render);
  if (data.dual.count !== missing) {
    el("h3", body, "聚合结果");
    note(body, data.dual.count + " 对故障给出相同的旧答案。");
    const counts = data.dual.interventions;
    table(body, ["干预后新版答案匹配", "旧索引", "上下文丢段"],
          [["只换索引", counts[0], counts[1]], ["直接给新版段落", counts[2], counts[3]]], [1,2]);
  }
  render(options[0].id);
}
function svg(tag, parent, attrs, content) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([key, val]) => element.setAttribute(key, String(val)));
  if (content != null) element.textContent = content;
  parent.append(element);
  return element;
}
const method = row => row.dtype === "fp16" ? "fp16" : row.overlap ? "overlap" : row.method === "full" ? "full" : "serial";
const settingLabel = row => method(row) + (row.block_size ? " " + fmt(row.block_size) : "");
const mebibytes = bytes => bytes == null ? null : bytes / 1048576;
const phases = ["transfer", "compute", "merge"];
const chartColors = ["#28364a", "#637998", "#a8b6cc"];
function chart(parent, title, rows, selectors, {budget = null, percent = false} = {}) {
  const figure = el("figure", parent, null, "evidence");
  el("h3", figure, title);
  const left = 132, width = 274, right = left + width, top = 34, dy = 23;
  const bottom = top + rows.length * dy;
  const plot = svg("svg", figure, {class:"chart", viewBox:"0 0 493 " + (bottom + 7), role:"img", "aria-label":title});
  const values = rows.map(row => selectors.map(read => read(row)));
  const sums = values.map(parts => parts.some(Number.isFinite) ? parts.reduce((a, b) => a + (b || 0), 0) : null);
  const max = percent ? 100 : Math.max(1, budget ? budget * 1.08 : 0, ...sums.filter(Number.isFinite));
  const tick = budget ? budget / 4 : max / 4;
  for (let i = 0; i <= 4; i++) {
    const v = i * tick;
    const x = left + width * v / max;
    svg("line", plot, {x1:x, x2:x, y1:top-4, y2:bottom, stroke:"#e4e7ec"});
    if (!budget || i < 4) svg("text", plot, {x, y:20, "text-anchor":"middle"}, fmt(v));
  }
  rows.forEach((row, i) => {
    const y = top + i * dy;
    svg("text", plot, {x:0, y:y+12}, settingLabel(row));
    let x = left;
    values[i].forEach((part, j) => {
      if (!Number.isFinite(part) || part <= 0) return;
      const barWidth = width * part / max;
      const rect = svg("rect", plot, {x, y, width:barWidth, height:14, rx:selectors.length === 1 ? 2 : 0, fill:chartColors[j]});
      svg("title", rect, {}, (percent ? phases[j] + " " : "") + fmt(part));
      x += barWidth;
    });
    svg("text", plot, {x:right+8, y:y+12}, sums[i] == null ? "—" : fmt(sums[i]) + (percent ? "%" : ""));
  });
  if (budget) {
    const x = left + width * budget / max;
    svg("line", plot, {x1:x, x2:x, y1:top-4, y2:bottom, stroke:"#b42318", "stroke-dasharray":"4 3"});
    svg("text", plot, {x, y:20, "text-anchor":"middle", fill:"#b42318"}, budget + " MiB");
  }
  if (percent) {
    const legend = el("figcaption", figure, null, "legend");
    phases.forEach(phase => el("span", legend, phase, "mono"));
  }
}
function gpu() {
  const root = get("gpu");
  heading(root, "GPU 剖析", "GPU Budget");
  const box = el("div", root, null, "workspace");
  const top = el("div", box, null, "topline");
  const body = el("div", box, null, "stage stack");
  const groups = new Map();
  for (const row of data.retrieval) {
    const key = row.rows + ":" + row.query_batch;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  if (!groups.size) {
    note(body, "当前归档没有 GPU 基准测量。");
    return;
  }
  const options = [...groups.keys()].map(id => {
    const [size, batch] = id.split(":").map(Number);
    return {id, label:fmt(size) + " rows · batch " + fmt(batch)};
  });
  const selected = groups.has("240000:32") ? "240000:32" : options.at(-1).id;
  picker(top, "实验规模", options, selected, render);
  el("span", top, fmt(data.budget) + " MiB 显存预算", "muted mono");
  function render(id) {
    body.replaceChildren();
    const rows = groups.get(id);
    const graphs = el("div", body, null, "charts");
    chart(graphs, "峰值显存 · MiB", rows, [r => mebibytes(r.peak_allocated_bytes)], {budget:data.budget});
    chart(graphs, "吞吐 · QPS", rows, [r => r.queries_per_second]);
    chart(graphs, "P95 批延迟 · ms", rows, [r => r.p95_batch_ms]);
    chart(graphs, "CUDA 阶段耗时占比", rows, phases.map(phase => r => {
      const time = r.phase_median_ms;
      const total = phases.reduce((sum, name) => sum + (time?.[name] || 0), 0);
      return total ? 100 * (time[phase] || 0) / total : null;
    }), {percent:true});
    note(body, "阶段占比以三阶段中位时长之和为分母。复制与计算可能并发。");
    table(body, ["配置","状态","峰值 MiB","估计下限 MiB","QPS","P95 ms","transfer ms","compute ms","merge ms"],
      rows.map(row => [settingLabel(row),row.status,fmt(mebibytes(row.peak_allocated_bytes)),
        fmt(mebibytes(row.estimated_minimum_cuda_bytes)),fmt(row.queries_per_second),fmt(row.p95_batch_ms),
        ...phases.map(phase => fmt(row.phase_median_ms?.[phase]))]), [0,1,2,3,4,5,6,7,8]);
  }
  render(selected);
}
let explorerJump;
function explorer() {
  const root = get("explorer");
  heading(root, "轨迹检索", "Explorer");
  const box = el("div", root, null, "workspace");
  const top = el("div", box, null, "topline");
  const search = el("input", top, null, "field");
  search.type = "search";
  search.placeholder = "搜索问题、请求 ID、批次或阶段";
  search.setAttribute("aria-label", search.placeholder);
  const causes = [...new Set(rows.map(run => run.cause).filter(Boolean))];
  const options = [{id:"",label:"全部根因"}, ...causes.map(id => ({id,label:causeLabels[id] || id,meta:id}))];
  let cause = "", page = 0;
  const filter = picker(top, "根因", options, cause, id => {
    cause = id;
    page = 0;
    list();
  });
  const body = el("div", box, null, "stage stack");
  const count = el("p", body, null, "muted mono");
  count.setAttribute("role", "status");
  const results = el("div", body);
  const pages = el("div", body, null, "group");
  const prev = button(pages, "上一页", () => { page--; list(); });
  const next = button(pages, "下一页", () => { page++; list(); });
  const request = el("div", body, null, "stack");
  search.addEventListener("input", () => { page = 0; list(); });
  const searchable = rows.map(run => [textOf(run),run.question_id,run.id,sourceOf(run),run.stage,
                                       run.index.version].join(" ").toLowerCase());

  function inspect(ref) {
    const run = at(ref);
    request.replaceChildren();
    el("h2", request, textOf(run));
    el("p", request, [run.id, sourceOf(run), run.stage].filter(Boolean).join(" · "), "mono muted");
    const q = stories.get(run.question_id);
    if (q?.as_of) el("p", request, "生效日期  " + q.as_of, "mono muted");
    if (run.model) el("p", request, "模型  " + run.model, "mono muted");
    strip(request, "诊断结论", causeLabels[run.cause] || value(run.cause), stateOf(run));
    chain(request, run, q);
    request.tabIndex = -1;
    request.focus();
  }
  function list() {
    const term = search.value.trim().toLowerCase();
    const matching = rows.map((run, i) => ({run, i})).filter(({run,i}) =>
      (!cause || run.cause === cause) && searchable[i].includes(term));
    results.replaceChildren();
    request.replaceChildren();
    const start = page * 15;
    count.textContent = fmt(matching.length) + " 条请求" + (matching.length ? " · 第 " + (page + 1) + " 页" : "");
    prev.disabled = !page;
    next.disabled = start + 15 >= matching.length;
    if (!matching.length) note(results, "无匹配请求。");
    else table(results, ["问题", "阶段／批次", "诊断", "请求"], matching.slice(start, start + 15).map(({run, i}) => {
      const link = button(null, textOf(run), () => inspect(i), "link");
      const summary = el("span");
      badge(summary, stateOf(run));
      el("span", summary, " " + (causeLabels[run.cause] || value(run.cause)));
      return [link, (run.stage || "run") + " · " + sourceOf(run), summary, run.id];
    }), [1,3]);
  }
  explorerJump = ref => {
    cause = "";
    filter.update("");
    search.value = at(ref).id;
    page = 0;
    list();
    inspect(ref);
  };
  list();
}
const views = {walkthrough, overview, dual, gpu, explorer};
const labels = ["过程演练", "实验总览", "双来源对照", "GPU 剖析", "轨迹检索"];
sources.forEach((id, index) => {
  const tab = button(get("tabs"), labels[index], () => showTab(id), "");
  tab.id = "tab-" + id;
  tab.setAttribute("role", "tab");
  tab.setAttribute("aria-controls", id);
  get(id).setAttribute("aria-labelledby", tab.id);
  tab.addEventListener("keydown", event => {
    const offset = event.key === "ArrowLeft" ? -1 : event.key === "ArrowRight" ? 1 : 0;
    if (!offset) return;
    event.preventDefault();
    showTab(sources[(index + offset + sources.length) % sources.length], true);
  });
  tabButtons.set(id, tab);
});
get("source").textContent = data.offline ? "公开样本 · 离线模拟" : data.commit ? "冻结实验 " + data.commit.slice(0,7) : "SQLite 归档";
document.querySelector(".brand").addEventListener("click", event => {
  event.preventDefault();
  showTab("walkthrough", true);
});
showTab("walkthrough");
"""
