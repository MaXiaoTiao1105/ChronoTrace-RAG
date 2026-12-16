"""One CLI for sample preparation and the minimal replay loop."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="chronotrace")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Sample HoH document groups")
    prepare.add_argument("--raw", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--count", type=int, default=3)
    prepare.add_argument("--seed", type=int, default=42)
    benchmark = commands.add_parser("prepare-benchmark", help="Freeze document-grouped development/holdout samples")
    benchmark.add_argument("--raw", type=Path, required=True)
    benchmark.add_argument("--output", type=Path, required=True, help="A new benchmark directory")
    benchmark.add_argument("--embedding-model", required=True, help="Local BGE tokenizer directory")
    benchmark.add_argument("--count", type=int, default=200)
    benchmark.add_argument("--stable-count", type=int, default=40)
    benchmark.add_argument("--seed", type=int, default=42)
    benchmark.add_argument("--exclude-doc-id", action="append", default=[],
                           help="Exclude a document found unsuitable during pre-evaluation data review")
    demo = commands.add_parser("demo", help="Run the CUDA old-index recovery loop")
    baseline = commands.add_parser("baseline", help="Normal RAG only; no injected fault or repair")
    for command in (demo, baseline):
        command.add_argument("--sample", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True, help="A new run directory")
        command.add_argument("--embedding-model", required=True, help="Local BGE model directory")
        command.add_argument("--generation-model", required=True, help="Local general Instruct model directory")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--k", type=int, default=5)
        command.add_argument("--block-size", type=int, help="Stream document windows of this size")
        command.add_argument("--verifier-model", help="Local MiniCheck-Flan-T5-Large directory (opt in)")
        command.add_argument("--support-threshold", type=float, default=0.9)
    baseline.add_argument("--limit", type=int, help="First N questions for a development smoke run")
    retrieval = commands.add_parser("benchmark-retrieval", help="Compare exact retrieval under a CUDA budget")
    retrieval.add_argument("--sample", type=Path, required=True)
    retrieval.add_argument("--embedding-model", required=True)
    retrieval.add_argument("--output", type=Path, required=True)
    retrieval.add_argument("--seed", type=int, default=42)
    retrieval.add_argument("--k", type=int, default=5)
    retrieval.add_argument("--query-batches", type=int, nargs="+", default=[8, 32])
    retrieval.add_argument("--blocks", type=int, nargs="+", default=[256, 8192])
    retrieval.add_argument("--stress-rows", type=int, nargs="*", default=[])
    retrieval.add_argument("--budget-mib", type=int, default=256)
    retrieval.add_argument("--repeats", type=int, default=30)
    retrieval.add_argument("--methods", nargs="+", help="Benchmark listed modes at the requested block sizes")
    retrieval.add_argument("--rerank-pool", type=int, help="FP16 shortlist size (default: max(64, 8*k), capped by rows)")
    retrieval.add_argument("--temporal-rows", type=int, help="Compare ID and date layouts at this stress corpus size")
    e2e = commands.add_parser("benchmark-e2e-check", help="Trace version faults with matching full and blocked retrieval")
    e2e.add_argument("--source", type=Path, required=True, help="Run directory with manifest and saved vectors")
    e2e.add_argument("--sample", type=Path, required=True)
    e2e.add_argument("--question-id", required=True)
    e2e.add_argument("--output", type=Path, required=True)
    e2e.add_argument("--generation-model", required=True)
    e2e.add_argument("--block-size", type=int, required=True)
    e2e.add_argument("--verifier-model")
    e2e.add_argument("--support-threshold", type=float, default=0.8)
    inspect = commands.add_parser("inspect", help="Read one recorded run or diagnosis")
    inspect.add_argument("--database", type=Path, required=True)
    inspect.add_argument("--id", required=True)
    diagnose = commands.add_parser("diagnose", help="Check a saved run using its recorded evidence")
    diagnose.add_argument("--database", type=Path, required=True)
    diagnose.add_argument("--id", required=True, help="Run ID")
    diagnose.add_argument("--final-only", action="store_true", help="Check only the final answer and citations")
    impact = commands.add_parser("impact", help="Trace requests for a document snapshot")
    impact.add_argument("--database", type=Path, required=True)
    impact.add_argument("--doc-id", required=True)
    impact.add_argument("--version", help="Applicable snapshot date (YYYY-MM-DD)")
    dossier = commands.add_parser("dossier", help="Save a document history and paired outcomes")
    dossier.add_argument("--database", type=Path, required=True)
    dossier.add_argument("--doc-id", required=True)
    triage = commands.add_parser("agent-triage", help="Investigate a request or document")
    triage.add_argument("--database", type=Path, required=True)
    triage.add_argument("--instruction", required=True)
    target = triage.add_mutually_exclusive_group(required=True)
    target.add_argument("--run-id")
    target.add_argument("--doc-id")
    execution = triage.add_mutually_exclusive_group()
    execution.add_argument("--dry-run", action="store_true")
    execution.add_argument("--apply", action="store_true")
    triage.add_argument("--mode", choices=["offline", "llm"], default="offline")
    triage.add_argument("--generation-model", help="Local model directory for LLM tool selection")
    incidents = commands.add_parser("incidents", help="Group anomalies by observed change")
    incidents.add_argument("--database", type=Path, required=True)
    diagnose.add_argument("--semantic", action="store_true", help="Use saved MiniCheck verification")
    faults = commands.add_parser("replay-faults", help="Run version faults, repairs and rollback on CUDA")
    faults.add_argument("--generation-fault-mode", choices=["simulated", "prompt-regression"],
                        default="simulated")
    faults.add_argument("--cases", type=Path, required=True, help="JSON case list with repo-relative paths")
    faults.add_argument("--generation-model", type=Path, required=True)
    faults.add_argument("--output", type=Path, required=True, help="New experiment directory")
    faults.add_argument("--verifier-model", help="Local MiniCheck-Flan-T5-Large directory (opt in)")
    faults.add_argument("--support-threshold", type=float, default=0.9)
    verify = commands.add_parser("verify-answers", help="Verify saved original answers without reference labels")
    verify.add_argument("--database", type=Path, required=True)
    verify.add_argument("--output", type=Path, required=True)
    verify.add_argument("--generation-model", required=True)
    verify.add_argument("--verifier-model", required=True)
    verify.add_argument("--support-threshold", type=float, default=0.9)
    verify.add_argument("--offset", type=int, default=0)
    verify.add_argument("--limit", type=int)
    verify.add_argument("--repair", action="store_true", help="Repair only after the new checks identify an error")
    for command in (diagnose, faults, verify):
        command.add_argument("--contrastive", action=argparse.BooleanOptionalAction, default=True,
                             help="Compare rejected claims with the previous version when MiniCheck is available")
    for command in (faults, verify):
        command.add_argument("--require-citation", action=argparse.BooleanOptionalAction, default=True,
                             help="Require exact passage ID citations on repaired answers")
    recorded = commands.add_parser("repair-traces", help="Repair dataset-independent JSONL records")
    recorded.add_argument("--input", type=Path, required=True)
    recorded.add_argument("--output", type=Path, required=True)
    recorded.add_argument("--generation-model", required=True)
    recorded.add_argument("--verifier-model", help="Use semantic checking; omit for graph-rule comparison")
    recorded.add_argument("--support-threshold", type=float, default=0.8)
    recorded.add_argument("--offset", type=int, default=0)
    recorded.add_argument("--limit", type=int)
    score = commands.add_parser("score-answer", help="Compare a short answer with its reference")
    for field in ("question", "answer", "reference"):
        score.add_argument("--" + field, required=True)
    metrics = commands.add_parser("repair-metrics", help="Aggregate repair evidence from SQLite")
    metrics.add_argument("--database", type=Path, required=True)
    report = commands.add_parser("report", help="Create a self-contained offline HTML report")
    report.add_argument("--database", type=Path, action="append", required=True,
                        help="Trace SQLite database (repeat to combine multiple runs)")
    report.add_argument("--retrieval-summary", type=Path)
    report.add_argument("--metrics", type=Path)
    report.add_argument("--dossiers-dir", type=Path)
    report.add_argument("--triage-dir", type=Path)
    report.add_argument("--output", type=Path, required=True)
    offline = commands.add_parser("demo-offline", help="Replay a public sample without model dependencies")
    offline.add_argument("--sample", type=Path, required=True)
    offline.add_argument("--output", type=Path, required=True, help="New or empty run directory")
    args = parser.parse_args()
    if args.command == "report":
        from rag_diag.report.html import write_report
        try:
            result = write_report(args.database, args.output, retrieval_summary=args.retrieval_summary,
                                  metrics=args.metrics, dossiers_dir=args.dossiers_dir, triage_dir=args.triage_dir)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    elif args.command == "demo-offline":
        from rag_diag.trace.offline_demo import demo_offline
        try:
            result = demo_offline(args.sample, args.output)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    elif args.command == "repair-traces":
        from rag_diag.trace.recorded import repair_records
        result = repair_records(args.input, args.output, args.generation_model,
                                verifier_model=args.verifier_model, support_threshold=args.support_threshold,
                                offset=args.offset, limit=args.limit)
    elif args.command == "verify-answers":
        from rag_diag.trace.verification import verify_saved
        result = verify_saved(args.database, args.output, args.generation_model, args.verifier_model,
                              offset=args.offset, limit=args.limit, repair=args.repair,
                              support_threshold=args.support_threshold, contrastive=args.contrastive,
                              require_citation=args.require_citation)
    elif args.command == "repair-metrics":
        from rag_diag.evaluation.repair_metrics import summarize_repair_records
        from rag_diag.storage.database import Store
        store = Store(args.database, read_only=True)
        try:
            result = summarize_repair_records(store.records())
        finally:
            store.close()
    elif args.command == "score-answer":
        from rag_diag.evaluation.answers import score_answer
        result = {"match": score_answer(args.question, args.answer, args.reference)}
    elif args.command == "prepare":
        from rag_diag.ingest.loader import prepare
        result = prepare(args.raw, args.output, args.count, args.seed)
    elif args.command == "prepare-benchmark":
        from rag_diag.ingest.loader import prepare_benchmark
        result = prepare_benchmark(args.raw, args.output, args.count, args.stable_count,
                                   args.seed, args.exclude_doc_id, args.embedding_model)
    elif args.command in ("demo", "baseline"):
        from rag_diag.trace.replay import demo
        result = demo(args.sample, args.output, args.embedding_model,
                      args.generation_model, args.seed, args.k,
                      baseline_only=args.command == "baseline", limit=getattr(args, "limit", None),
                      block_size=args.block_size, verifier_model=args.verifier_model,
                      support_threshold=args.support_threshold)
    elif args.command == "replay-faults":
        from rag_diag.faults.replay import replay_faults
        result = replay_faults(args.cases, args.generation_model, args.output,
                               generation_fault_mode=args.generation_fault_mode,
                               verifier_model=args.verifier_model, support_threshold=args.support_threshold,
                               contrastive=args.contrastive, require_citation=args.require_citation)
    elif args.command == "benchmark-e2e-check":
        from rag_diag.trace.retrieval_benchmark import benchmark_e2e
        result = benchmark_e2e(args.source, args.sample, args.question_id, args.output,
                               args.generation_model, args.block_size, verifier_model=args.verifier_model,
                               support_threshold=args.support_threshold)
    elif args.command == "benchmark-retrieval":
        from rag_diag.trace.retrieval_benchmark import benchmark
        result = benchmark(args.sample, args.output, args.embedding_model, seed=args.seed, k=args.k,
                           query_batches=args.query_batches, blocks=args.blocks, stress_rows=args.stress_rows,
                           budget_mib=args.budget_mib, repeats=args.repeats, methods=args.methods,
                           rerank_pool=args.rerank_pool, temporal_rows=args.temporal_rows)
    else:
        from rag_diag.storage.database import Store
        if not args.database.is_file():
            parser.error("Database does not exist")
        store = Store(args.database, read_only=args.command not in ("agent-triage", "dossier"))
        try:
            if args.command == "dossier":
                from rag_diag.diagnosis.dossier import build_dossier
                result = build_dossier(store, args.doc_id)
            elif args.command == "agent-triage":
                from rag_diag.diagnosis.agent import investigate_and_propose
                generator = None
                if args.mode == "llm":
                    if not args.generation_model:
                        parser.error("LLM triage requires --generation-model")
                    from rag_diag.generation.client import Generator
                    generator = Generator(args.generation_model)
                result = investigate_and_propose(store, args.instruction, run_id=args.run_id, doc_id=args.doc_id,
                                                 generator=generator, apply=args.apply)
            elif args.command == "incidents":
                from rag_diag.diagnosis.incidents import consolidate_incidents
                result = consolidate_incidents(store)
            elif args.command == "impact":
                from rag_diag.diagnosis.impact import document_impact
                result = document_impact(store, args.doc_id, args.version)
            else:
                result = store.get(args.id)
            if args.command == "diagnose":
                from rag_diag.diagnosis.root_cause import diagnose, diagnose_output
                if args.final_only:
                    result = diagnose_output(result)
                else:
                    catalog = store.lookup(result.get("catalog_id", "catalog"), {}).get("passages", [])
                    check = store.lookup("verification-" + args.id) if args.semantic else None
                    result = diagnose(result, catalog, semantic_result=check, contrastive=args.contrastive)
        finally:
            store.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
