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
    baseline.add_argument("--limit", type=int, help="First N questions for a development smoke run")
    inspect = commands.add_parser("inspect", help="Read one recorded run or diagnosis")
    inspect.add_argument("--database", type=Path, required=True)
    inspect.add_argument("--id", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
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
                      baseline_only=args.command == "baseline", limit=getattr(args, "limit", None))
    else:
        from rag_diag.storage.database import Store
        if not args.database.is_file():
            parser.error("Database does not exist")
        store = Store(args.database)
        try:
            result = store.get(args.id)
        finally:
            store.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
