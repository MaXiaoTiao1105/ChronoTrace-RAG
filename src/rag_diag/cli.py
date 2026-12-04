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
    demo = commands.add_parser("demo", help="Run the CUDA old-index recovery loop")
    demo.add_argument("--sample", type=Path, required=True)
    demo.add_argument("--output", type=Path, required=True, help="A new run directory")
    demo.add_argument("--embedding-model", required=True, help="Local BGE model directory")
    demo.add_argument("--generation-model", required=True, help="Local instruction model directory")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--k", type=int, default=5)
    inspect = commands.add_parser("inspect", help="Read one recorded run or diagnosis")
    inspect.add_argument("--database", type=Path, required=True)
    inspect.add_argument("--id", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        from rag_diag.ingest.loader import prepare
        result = prepare(args.raw, args.output, args.count, args.seed)
    elif args.command == "demo":
        from rag_diag.trace.replay import demo
        result = demo(args.sample, args.output, args.embedding_model,
                      args.generation_model, args.seed, args.k)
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
