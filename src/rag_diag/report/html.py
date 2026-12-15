"""Render recorded evidence into one offline HTML file."""

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

from rag_diag.diagnosis.incidents import ACTIONS
from rag_diag.storage.database import Store


UNREPORTED = "未记录"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else {}


def _diff(before, after):
    # Split Han characters even when a word starts with a Latin character.
    tokenize = re.compile(r"[\u3400-\u9fff]|[^\W\u3400-\u9fff]+|\s+|[^\w\s]")
    old, new = tokenize.findall(before), tokenize.findall(after)
    return [[op, "".join(old[i:j]), "".join(new[k:l])]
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


def _read_traces(databases):
    runs, investigations, dossiers = [], {}, {}
    for path in map(Path, databases):
        store = Store(path, read_only=True)
        try:
            records = store.records()
        finally:
            store.close()
        by_id = {row["id"]: row["payload"] for row in records}
        children = {(row["kind"], row["parent_id"]): row["payload"] for row in records}
        manifest = by_id.get("manifest", {})
        diffs = {}
        for row in records:
            run_id, kind, payload = row["id"], row["kind"], row["payload"]
            if kind == "agent_investigation":
                investigations[run_id] = payload
            elif kind == "dossier":
                dossiers[run_id] = payload
            elif kind == "run":
                question = payload.get("question") or {}
                diagnosed = children.get(("diagnosis", run_id), {})
                index = by_id.get(payload.get("index_version"), {})
                catalog_id = payload.get("catalog_id", "catalog")
                history_key = (catalog_id, question.get("doc_id"), question.get("as_of"))
                if history_key not in diffs:
                    history = sorted(
                        (p for p in by_id.get(catalog_id, {}).get("passages", [])
                         if p.get("doc_id") == question.get("doc_id") and p.get("snapshot_date")
                         and (not question.get("as_of") or p["snapshot_date"] <= question["as_of"])),
                        key=lambda p: p["snapshot_date"])
                    diffs[history_key] = None
                    if len(history) >= 2:
                        before, after = history[-2:]
                        diffs[history_key] = {"before": before["id"], "after": after["id"],
                                              "parts": _diff(before.get("text", ""), after.get("text", ""))}
                runs.append({
                    "id": run_id, "parent": row["parent_id"], "source": path.parent.name,
                    "question": question, "stage": payload.get("replay_stage"), "diagnosis": diagnosed,
                    "first": ACTIONS.get(diagnosed.get("cause"), (None, None))[0],
                    "index": {"version": payload.get("index_version"),
                              "passage_ids": payload.get("index_passage_ids"),
                              "rollback": index.get("rollback_index_version"),
                              "digest": index.get("vectors_sha256")},
                    "candidates": payload.get("candidates"), "context": payload.get("context"),
                    "answer": payload.get("answer"), "citations": payload.get("citations"),
                    "unresolved": payload.get("unknown_citations"), "resolved": payload.get("cited_passage_ids"),
                    "prompt_version": payload.get("prompt_version"), "prompt": payload.get("prompt"),
                    "model": manifest.get("generation_model", payload.get("model_type")),
                    "verification": children.get(("answer_verification", run_id)),
                    "diff": diffs[history_key],
                })
    return runs, investigations, dossiers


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
        distribution = Counter(run["diagnosis"].get("cause") for run in runs if run["diagnosis"])
    return {"samples": sample if sample is not None else len({r["question"].get("id") or r["id"] for r in runs}),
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


def write_report(databases, output, *, retrieval_summary=None, metrics=None, dossiers_dir=None, triage_dir=None):
    output = Path(output)
    if any(output.resolve() == Path(source).resolve()
           for source in [*databases, metrics, retrieval_summary] if source is not None):
        raise ValueError("Report output must differ from its input files")
    runs, investigations, dossiers = _read_traces(databases)
    investigations.update(_optional_records(triage_dir, "investigation_id"))
    dossiers.update(_optional_records(dossiers_dir, "dossier_id"))
    # A supplemental export may contain the same dossier or investigation.
    frozen = _read(metrics)
    retrieval = _read(retrieval_summary) if retrieval_summary else frozen.get("experiment_a", {})
    budget = retrieval.get("manifest", {}).get("budget_bytes", 256 * 1024**2)
    data = {
        "overview": _overview(frozen, runs), "runs": runs, "dual": _dual(frozen, metrics),
        "investigations": list(investigations.values()), "dossiers": list(dossiers.values()),
        "retrieval": retrieval.get("settings", []), "budget": budget / 1024**2,
        "commit": frozen.get("commit"), "offline": frozen.get("mode") == "offline_simulation",
    }
    # HTML raw-text elements do not decode entities. JSON Unicode escapes
    # preserve the actual text without allowing an injected closing tag.
    serialized = json.dumps(data, ensure_ascii=False, allow_nan=False).translate(
        str.maketrans({"<": r"\u003c", ">": r"\u003e", "&": r"\u0026",
                       "\u2028": r"\u2028", "\u2029": r"\u2029"}))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(PAGE.replace("<!--DATA-->", serialized), encoding="utf-8")
    return {"output": str(output), "runs": len(runs), "paired_cases": len(data["dual"]["cases"]),
            "investigations": len(investigations), "dossiers": len(dossiers),
            "retrieval_settings": len(data["retrieval"])}


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>ChronoTrace · RAG 诊断回放</title>
<style>
:root { color-scheme:light; --ink:#16243b; --muted:#485976; --accent:#075c67; --line:#dce5ee;
        --paper:#f2f5f9; --amber:#a33630; font-family:Inter,system-ui,sans-serif; scroll-padding-top:4rem }
* { box-sizing:border-box }
[hidden] { display:none !important }
body { margin:0; background:var(--paper); color:var(--ink); line-height:1.55 }
header { background:linear-gradient(112deg,#102440,#183959 68%,#0c6268); color:white; padding:3rem 1.25rem 2.4rem }
h1,h2,h3,p { margin:0 0 .65rem }
h1 { font-size:clamp(2rem,5vw,3.4rem); letter-spacing:-.05em; line-height:1.12 }
h2 { font-size:clamp(1.4rem,3vw,1.85rem); letter-spacing:-.03em }
h3 { font-size:1rem } header p { color:#c4dce5; margin-top:.9rem }
.wrap { max-width:1280px; margin:auto }
nav { position:sticky; top:0; z-index:1; background:white; border-bottom:1px solid var(--line); overflow:auto }
nav .wrap { display:flex; gap:.4rem 1.4rem; padding:.75rem 1.2rem; white-space:nowrap }
a { color:var(--accent); font-weight:650; text-decoration-thickness:1px; text-underline-offset:.2em }
main { padding:1.3rem 1rem 3rem }
section.panel { padding:clamp(1rem,2.4vw,1.8rem); margin:0 0 1rem; border:1px solid var(--line);
  border-radius:1rem; background:white; box-shadow:0 4px 18px #17345308 }
.grid, .stages, .split, .charts { display:grid; gap:.75rem }
.grid { grid-template-columns:repeat(auto-fit,minmax(135px,1fr)); margin:.85rem 0 }
.stages { grid-template-columns:repeat(4,minmax(0,1fr)); margin:1rem 0 }
.split, .charts { grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr)); margin:.75rem 0 }
.tile { background:#edf5f7; padding:.75rem 1rem; border-radius:.65rem }
.tile strong { font-size:1.5rem; display:block; color:var(--accent) }
.stage,figure { border:1px solid var(--line); padding:.7rem; border-radius:.65rem; min-width:0; margin:0 }
.stage.first { border:2px solid #bc463b; background:#fff4f1 }
.stage.first h3 { color:var(--amber) }
.controls { display:flex; flex-wrap:wrap; align-items:end; gap:.8rem; margin:.8rem 0 }
label { display:grid; gap:.3rem; font-size:.875rem; font-weight:650; min-width:0 }
select,input,button { font:inherit; color:inherit; padding:.4rem .6rem; background:white; border:1px solid #9caec3; border-radius:.4rem; max-width:100% }
select { width:min(480px,75vw); text-overflow:ellipsis }
button { cursor:pointer; color:var(--accent) } :focus-visible { outline:2px solid #08778a; outline-offset:2px }
.muted,figcaption { color:var(--muted); font-size:.88rem }
.table { overflow:auto; margin:.65rem 0 1rem }
table { width:100%; border-collapse:collapse; text-align:left; font-variant-numeric:tabular-nums }
td,th { padding:.52rem .68rem; border-bottom:1px solid var(--line); vertical-align:top }
th { color:#253e57; background:#f2f7fa; white-space:nowrap }
summary { color:var(--accent); cursor:pointer; font-weight:640; overflow-wrap:anywhere }
details { margin:.5rem 0; padding:.32rem .55rem; border-radius:.4rem; background:#f3f7fa }
pre { white-space:pre-wrap; overflow-wrap:anywhere; font-size:.83rem; max-height:25rem; overflow:auto }
p,li,td { overflow-wrap:anywhere } ol,ul { padding-left:1.4rem }
.diff { white-space:pre-wrap; margin:.65rem 0; padding:.7rem; border-radius:.5rem; background:#f3f7fa }
del { background:#f9d6d2; color:#762f2a } ins { background:#d6eedc; color:#165431; text-decoration:none }
svg { display:block; width:100%; height:auto; font:12px system-ui,sans-serif; fill:var(--ink) }
@media(max-width:880px) { .stages { grid-template-columns:repeat(2,minmax(0,1fr)) } }
@media(max-width:480px) { .stages { grid-template-columns:minmax(0,1fr) } }
</style>
</head>
<body>
<header><div class="wrap"><h1>ChronoTrace</h1><p id="subtitle">RAG 诊断回放</p></div></header>
<nav aria-label="报告导航"><div class="wrap">
<a href="#overview">总览</a><a href="#replay">证据回放</a><a href="#dual">双来源对照</a>
<a href="#audit">调查与档案</a><a href="#gpu">GPU 剖析</a>
</div></nav>
<main class="wrap">
<noscript>启用 JavaScript 后可查看报告与交互控件。</noscript>
<section class="panel" id="overview"><h2>诊断总览</h2><div id="kpis" class="grid"></div><div id="metrics"></div></section>
<section class="panel" id="replay"><h2>四阶段证据回放</h2>
<div class="controls"><label>查找问题或请求<input id="search" type="search" placeholder="问题、文档、请求或阶段"></label>
<label>根因<select id="cause"></select></label><label>请求<select id="request"></select></label></div>
<p class="muted" id="matches" role="status"></p><div id="evidence"></div></section>
<section class="panel" id="dual"><h2>同一旧答案的两种来源</h2><div id="dual-aggregate"></div>
<label id="pair-control">并排查看成对请求<select id="pair"></select></label><div id="pair-evidence"></div></section>
<section class="panel" id="audit"><h2>调查时间轴与文档档案</h2><div class="split">
<div id="investigations"><h3>Agent 调查时间轴</h3></div>
<div id="dossiers"><h3>文档档案</h3></div></div></section>
<section class="panel" id="gpu"><h2>GPU 显存预算与延迟</h2>
<label id="gpu-control">实验规模<select id="setting"></select></label><div id="gpu-charts" class="charts"></div>
<div id="gpu-table"></div></section>
</main>
<script id="report-data" type="application/json"><!--DATA--></script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("report-data").textContent);
const get = id => document.getElementById(id);
const missing = "未记录";
const show = value => value === null || value === undefined || value === "" ? missing : String(value);
const fmt = value => Number.isFinite(value) ? Number(value.toFixed(2)).toLocaleString("zh-CN") : missing;
function node(tag, value, parent, className) {
  const item = document.createElement(tag);
  if (value !== undefined) item.textContent = show(value);
  if (className) item.className = className;
  if (parent) parent.append(item);
  return item;
}
function detail(parent, title) {
  const box = node("details", undefined, parent);
  node("summary", title, box);
  return box;
}
function raw(parent, title, value) {
  node("pre", JSON.stringify(value, null, 2), detail(parent, title));
}
function table(parent, cols, rows) {
  const t = node("table", undefined, node("div", undefined, parent, "table"));
  const header = node("tr", undefined, node("thead", undefined, t));
  for (const col of cols) node("th", col, header).scope = "col";
  const body = node("tbody", undefined, t);
  for (const values of rows) {
    const row = node("tr", undefined, body);
    values.forEach((value, i) => {
      const cell = node(i ? "td" : "th", value, row);
      if (!i) cell.scope = "row";
    });
  }
}
function option(target, value, label) {
  const item = node("option", label, target);
  item.value = value;
}
function diff(parent, parts) {
  const text = node("div", undefined, parent, "diff");
  for (const [op, before, after] of parts) {
    if (op === "equal") text.append(document.createTextNode(before));
    else {
      if (before) node("del", before, text);
      if (after) node("ins", after, text);
    }
  }
}
function overview() {
  const o = data.overview;
  for (const [label, value] of [["评测样本", o.samples], ["回放记录", data.runs.length],
        ["模拟故障", o.faults], ["稳定对照题", o.stable]]) {
    const tile = node("div", label, get("kpis"), "tile");
    node("strong", value, tile);
  }
  const target = get("metrics");
  const buckets = Object.entries(o.distribution).sort((a,b) => b[1] - a[1]);
  table(target, ["已记录的诊断结论", "次数"], buckets);
  if (!o.graded) return node("p", "未提供独立评测指标。", target, "muted");
  table(target, ["故障组", "末端异常", "末端根因命中", "缺索引成员 · 证据不足",
        "缺候选 · 证据不足", "结构＋数字", data.offline ? "结构＋模拟支持分" : "结构＋MiniCheck"], o.grades);
  table(target, ["处置", "错误恢复", "保持正确", "旧答案重现"], o.outcomes);
  if (o.normal[0] !== missing) node("p", "常规问答新版答案匹配  " + o.normal.join(" → "), target);
}
const runs = data.runs;
const byRun = new Map(runs.map((run, i) => [run.id, i]));
const causeOf = run => run.diagnosis.cause || missing;
const request = get("request");
const cause = get("cause");
option(cause, "", "全部根因");
for (const item of [...new Set(runs.map(causeOf))].sort()) option(cause, item, item);
function filter(preferred) {
  const current = preferred ?? request.value;
  const term = get("search").value.trim().toLowerCase();
  request.replaceChildren();
  runs.forEach((run, i) => {
    const text = [run.question.text, run.question.id, run.question.doc_id, run.stage, run.id, run.source];
    if ((!cause.value || cause.value === causeOf(run)) && text.join(" ").toLowerCase().includes(term))
      option(request, i, (run.stage || run.source) + " · " + show(run.question.text || run.id));
  });
  if ([...request.options].some(item => item.value === current)) request.value = current;
  get("matches").textContent = request.options.length + " 条匹配记录";
  replay();
}
function passages(parent, rows) {
  if (!rows?.length) return node("p", rows ? "无段落" : missing, parent, "muted");
  for (const p of rows) {
    const box = detail(parent, [p.rank && "#" + p.rank, p.id, p.score != null && fmt(p.score)].filter(Boolean).join(" · "));
    node("pre", p.text, box);
  }
}
function replay() {
  const target = get("evidence");
  target.replaceChildren();
  if (request.selectedIndex < 0) return node("p", "无匹配请求。", target, "muted");
  const run = runs[Number(request.value)];
  node("h3", run.question.text || run.id, target);
  node("p", [run.id, run.question.as_of, causeOf(run)].filter(Boolean).join(" · "), target, "muted");
  const stages = node("div", undefined, target, "stages");
  const blocks = [["index","Index Snapshot"], ["retrieval","Top-k Candidates"],
                  ["context","Final Context"], ["generation","Answer / Citations / MiniCheck"]];
  const [index, retrieved, context, answer] = blocks.map(([key, title]) => {
    const first = run.first === key;
    const block = node("div", undefined, stages, first ? "stage first" : "stage");
    node("h3", title, block);
    if (first) node("p", "最早出错阶段", block, "muted");
    return block;
  });
  node("p", run.index.version, index);
  node("p", "适用段落 · " + show(run.diagnosis.expected_passage), index);
  if (run.index.passage_ids) {
    const expected = run.diagnosis.expected_passage;
    if (expected) node("p", run.index.passage_ids.includes(expected) ? "适用段落已入索引" : "索引中缺少适用段落", index);
    raw(index, "索引成员 · " + run.index.passage_ids.length, run.index.passage_ids);
  }
  if (run.index.rollback || run.index.digest) raw(index, "索引指纹与回滚指针", run.index);
  passages(retrieved, run.candidates);
  passages(context, run.context);
  node("p", run.answer, answer);
  node("p", "引用 · " + show(run.citations?.join("、")), answer, "muted");
  raw(answer, "引用映射与提示词", {resolved:run.resolved, unresolved:run.unresolved,
      prompt_version:run.prompt_version, model:run.model, prompt:run.prompt});
  if (run.verification) {
    const v = run.verification;
    node("p", (data.offline ? "模拟支持分" : show(v.version)) +
         " · " + show(v.status) + " · 阈值 " + fmt(v.support_threshold), answer);
    if (v.claims?.length)
      table(answer, ["声明","支持分"], v.claims.map((claim, i) => [claim, fmt(v.support_scores?.[i])]));
    if (v.reasons?.length) node("p", v.reasons.join("、"), answer, "muted");
  } else node("p", "未记录 MiniCheck 核验。", answer, "muted");
  if (run.diff) {
    const box = detail(target, run.diff.before + " → " + run.diff.after + " · 条款差异");
    box.open = true;
    diff(box, run.diff.parts);
  }
}
get("search").addEventListener("input", () => filter());
cause.addEventListener("change", () => filter());
request.addEventListener("change", replay);
function jump(id) {
  if (!byRun.has(id)) return;
  cause.value = "";
  get("search").value = "";
  filter(String(byRun.get(id)));
  get("replay").scrollIntoView();
  request.focus({preventScroll:true});
}
function dual() {
  const target = get("dual-aggregate");
  const {count, cases, interventions} = data.dual;
  const pair = get("pair");
  if (count !== missing) {
    node("p", count + " 对故障出现相同旧答案", target);
    table(target, ["干预后新版答案匹配", "旧索引", "上下文丢段"],
      [["仅换索引", ...interventions.slice(0,2)], ["直接给新版段落", ...interventions.slice(2)]]);
  }
  const pairs = Object.entries(cases);
  get("pair-control").hidden = !pairs.length;
  if (!pairs.length) return node("p", "未提供成对干预记录。", get("pair-evidence"), "muted");
  const runId = entry => typeof entry === "string" ? entry : entry?.run_id;
  for (const [id, row] of pairs) option(pair, id, runs[byRun.get(runId(row.index_fault))]?.question.text || id);
  function render() {
    const matrix = get("pair-evidence");
    matrix.replaceChildren();
    const row = cases[pair.value];
    const grid = node("div", undefined, matrix, "split");
    for (const [label, keys] of [
      ["旧索引", ["index_fault", "index_fix_index_fault", "manual_context_index_fault"]],
      ["上下文丢段", ["context_fault", "index_fix_context_fault", "manual_context_context_fault"]]
    ]) {
      const column = node("div", undefined, grid, "stage");
      node("h3", label, column);
      keys.forEach((kind, i) => {
        const evidence = row[kind];
        const id = runId(evidence);
        const run = runs[byRun.get(id)];
        const box = detail(column, ["原始故障", "仅换索引", "直接给新版段落"][i]);
        box.open = true;
        node("p", run?.answer ?? evidence?.answer, box);
        if (run) node("button", "查看该请求", box).addEventListener("click", () => jump(run.id));
        else if (id) node("p", id, box, "muted");
      });
    }
  }
  pair.addEventListener("change", render);
  render();
}
function audit() {
  const tools = get("investigations");
  const documents = get("dossiers");
  if (!data.investigations.length) node("p", "未记录调查。", tools, "muted");
  for (const entry of data.investigations) {
    const box = detail(tools, [entry.doc_id, entry.mode, entry.dry_run ? "预演" : "处置", entry.investigation_id].filter(Boolean).join(" · "));
    node("p", entry.instruction, box);
    const timeline = node("ol", undefined, box);
    for (const step of entry.steps || []) {
      const tool = detail(node("li", undefined, timeline), step.tool + " · " + fmt(step.elapsed_ms) + " ms");
      node("pre", JSON.stringify({input:step.input, evidence_refs:step.evidence_refs, output:step.output}, null, 2), tool);
    }
    raw(box, "归并后的关联事件", entry.related_incidents || []);
    raw(box, "处置结果与回滚指针", {applied:entry.applied, proposal:entry.proposal, execution:entry.execution});
    if (byRun.has(entry.run_id))
      node("button", "查看调查请求", box).addEventListener("click", () => jump(entry.run_id));
  }
  if (!data.dossiers.length) node("p", "未记录文档档案。", documents, "muted");
  for (const entry of data.dossiers) {
    const box = detail(documents, [entry.doc_id, entry.dossier_id].filter(Boolean).join(" · "));
    for (const change of entry.changes || []) {
      const snapshots = detail(box, show(change.before?.id) + " → " + show(change.after?.id));
      node("pre", change.diff, snapshots);
    }
    raw(box, "归并事件与影响请求", {incidents:entry.incidents, affected:entry.affected_questions});
    raw(box, "处置与回滚操作", entry.actions || []);
    for (const [kind, title] of [["affected","受影响请求复测"], ["stable_controls","稳定对照复测"]]) {
      const pairs = entry.comparisons?.[kind] || [];
      const group = detail(box, title + " · " + pairs.length);
      for (const pair of pairs) {
        const item = detail(group, pair.question_id);
        const results = [pair.before, ...[pair.after].flat()];
        table(item, ["回合", "答案", "诊断或验收", "索引"],
          results.map((r,i) => [i ? "复测 " + i : "原始", r?.answer, r?.cause || r?.check, r?.index_version]));
        raw(item, "关联记录", pair);
      }
    }
  }
}
function gpu() {
  const selector = get("setting");
  const charts = get("gpu-charts");
  if (!data.retrieval.length) {
    get("gpu-control").hidden = true;
    return node("p", "未提供 GPU 基准测量。", charts, "muted");
  }
  const groups = new Map();
  for (const row of data.retrieval) {
    const key = row.rows + " rows · batch " + row.query_batch;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(row);
  }
  for (const key of groups.keys()) option(selector, key, key);
  selector.value = [...groups.keys()].at(-1);
  const method = r => r.dtype === "fp16" ? "fp16" : r.overlap ? "overlap" : r.method === "full" ? "full" : "serial";
  const label = r => method(r) + (r.block_size ? " · " + r.block_size : "");
  function plot(title, rows, series, limit) {
    const f = node("figure", undefined, charts);
    node("h3", title, f);
    const values = rows.map(r => series.map(s => s.value(r)));
    const max = Math.max(1, (limit || 0) * 1.08, ...values.flat().map(x => x || 0));
    const left = 108, width = 194, top = 26, stride = 24;
    function svg(tag, parent, attrs, value) {
      const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
      for (const [key, val] of Object.entries(attrs)) el.setAttribute(key, val);
      if (value !== undefined) el.textContent = value;
      parent.append(el);
      return el;
    }
    const image = svg("svg", f, {viewBox:"0 0 367 " + (top + rows.length * stride + 4), role:"img", "aria-label":title});
    rows.forEach((row,i) => {
      const y = top + stride * i;
      svg("text", image, {x:0, y:y + 11}, label(row));
      let x = left;
      values[i].forEach((v,j) => {
        if (!Number.isFinite(v)) return;
        const part = v * width / max;
        const bar = svg("rect", image, {x, y, width:part, height:14, fill:series[j].color});
        svg("title", bar, {}, series[j].label + " · " + fmt(v));
        x += part;
      });
      const good = values[i].some(Number.isFinite);
      const sum = values[i].reduce((a,b) => a + (b || 0), 0);
      svg("text", image, {x:left+width+5, y:y+11}, good ? fmt(sum) : row.status);
    });
    if (limit) {
      const x = left + width * limit / max;
      svg("line", image, {x1:x, x2:x, y1:16, y2:top + rows.length * stride,
                          stroke:"#b2382e", "stroke-width":2, "stroke-dasharray":"4 3"});
      svg("text", image, {x:x-2, y:12, "text-anchor":"end", fill:"#a33630"}, limit + " MiB 预算");
    }
  }
  function render() {
    charts.replaceChildren();
    const target = get("gpu-table");
    target.replaceChildren();
    const rows = groups.get(selector.value);
    const memory = r => r.peak_allocated_bytes == null ? null : r.peak_allocated_bytes / 1048576;
    for (const [title,name,value,limit] of [
      ["峰值已分配显存 · MiB","峰值",memory,data.budget],
      ["吞吐 · QPS","QPS",r => r.queries_per_second],
      ["P95 批延迟 · ms","P95",r => r.p95_batch_ms]
    ]) plot(title, rows, [{label:name, value, color:"#168191"}], limit);
    const phases = [["transfer","#5879c4"],["compute","#218774"],["merge","#b86a21"]];
    const share = (row, name) => {
      const times = row.phase_median_ms;
      const total = phases.reduce((sum, [p]) => sum + (times?.[p] || 0), 0);
      return total ? 100 * times[name] / total : null;
    };
    plot("CUDA 阶段耗时占比 · %", rows, phases.map(([name,color]) => ({label:name,color,value:r => share(r,name)})));
    node("p", "transfer（蓝） / compute（绿） / merge（棕）。比例以三阶段中位耗时之和为分母。并行阶段可能重叠。", target, "muted");
    table(target, ["配置","状态","峰值 MiB","估计下限 MiB","QPS","P95 ms","transfer ms","compute ms","merge ms"],
      rows.map(r => [label(r),r.status,fmt(memory(r)),fmt(r.estimated_minimum_cuda_bytes / 1048576),
         fmt(r.queries_per_second),fmt(r.p95_batch_ms),
         ...phases.map(([phase]) => fmt(r.phase_median_ms?.[phase]))]));
  }
  selector.addEventListener("change", render);
  render();
}
get("subtitle").textContent += data.offline ? " · 公开样本确定性模拟" : data.commit ? " · " + data.commit.slice(0,7) : "";
overview();
filter(String(runs.findIndex(run => run.first)));
dual();
audit();
gpu();
</script>
</body>
</html>
"""
