# Project instructions

## Project scope

This project implements the second assignment: a reproducible RAG failure replay and diagnosis tool. The project must record document and index versions, retrieval candidates, final context, prompt/model versions, answers, citations, diagnosis results, and repair actions.

Do not write code until the architecture or the relevant change has been discussed and accepted by the user.

## Repository structure

Keep reusable production code under `src/rag_diag/`:

- `domain/`: core data models and enums only.
- `ingest/`: document loading, versioning, and chunking.
- `embedding/`: calls to an existing embedding model and manages GPU encoding.
- `retrieval/`: full-matrix retrieval, blocked top-k retrieval, and date/version filters.
- `generation/`: model client, prompt construction, and citation handling.
- `trace/`: end-to-end request recording and replay.
- `faults/`: reproducible injection of the three required RAG failures.
- `diagnosis/`: transparent rule-based root-cause diagnosis and later extensions.
- `repair/`: index rebuild, context repair, and prompt rollback actions.
- `storage/`: SQLite schema and persistence access.
- `cli.py` and `config.py`: the single command-line entry point and configuration loading.

Use these top-level directories for project support:

- `configs/`: versioned default configurations only.
- `data/sample/`: small, public, reproducible sample data.
- `data/schemas/`: input and record format descriptions.
- `docs/`: architecture, data format, and runbook documentation.
- `local/`: local-only experiments, tests, runs, databases, and model files. This directory must remain ignored by Git.

Do not create parallel application implementations outside `src/rag_diag/`. Keep experiment runners and one-off analysis scripts in `local/`.

## Programming principles

1. Reuse mature libraries instead of reimplementing them. Use existing embedding models, PyTorch and/or FAISS for vector operations, SQLite for persistence, and an existing OpenAI-compatible model client.
2. Do not implement a model, tokenizer, vector database, or general tracing framework ourselves.
3. The project-specific code should focus on document/version provenance, blocked top-k merging, end-to-end RAG records, fault injection, diagnosis, repair, and replay.
4. Keep the implementation small and direct. Avoid speculative abstractions, plugin systems, event buses, and multiple RAG frameworks unless a concrete requirement justifies them.
5. Each module should have one responsibility. Keep interfaces explicit and avoid hidden global state.
6. Use deterministic configurations and record the random seed, data version, model version, index version, and Git commit for every reproducible run.
7. Store structured events through `trace/` and `storage/`; do not scatter incompatible logging formats through the codebase.
8. Preserve evidence. A diagnosis or repair must be traceable to recorded document versions, candidates, context, prompts, model outputs, or configuration changes.

## Dependency policy

Prefer a small dependency set. Do not introduce LlamaIndex, LangChain, Haystack, or another full RAG framework merely for convenience, and do not combine multiple such frameworks in the first version. Add a dependency only when it removes substantial code or is required by the assignment.

## Git policy

The public repository should contain only reusable core code, default configuration, small public sample data, documentation, packaging metadata, and the license.

Do not commit:

- `local/`;
- one-off experiment scripts and large test collections;
- notebooks, generated plots, reports, logs, or run databases;
- model weights, vector files, large datasets, or private data;
- API keys, secrets, or machine-specific paths;
- temporary fault labels and local evaluation outputs.

Never commit or push changes directly to `main`. Create a new branch for each new feature or independent change, and commit only on that branch. Merge into `main` only when the user authorizes the merge; keep `main` runnable. Make one logical change per commit and use concise prefixes such as `feat:`, `fix:`, `docs:`, `refactor:`, and `chore:`. Before committing, check the branch and diff and confirm that local data, credentials, and generated artifacts are absent.

The local checkout is the source of code changes; the remote GPU checkout is its execution copy. Synchronize committed code through Git and verify that both checkouts use the same branch and commit before running. Do not edit tracked code independently on the remote node. Keep datasets, model caches, and run outputs outside Git, and record the dataset revision and checksum alongside each run.

If a small smoke test later becomes valuable to public users, add only that minimal test deliberately; do not automatically publish the local test suite.

## Command and artifact principle

The core workflow should eventually be exposed through one CLI rather than many unrelated scripts. The expected conceptual commands are ingestion, index building, querying, fault injection, diagnosis, replay, and repair. Keep generated outputs in `local/` unless the user explicitly requests a public example artifact.
