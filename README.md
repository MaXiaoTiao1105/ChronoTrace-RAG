# ChronoTrace-RAG

A small, document-scoped RAG replay tool. The first implementation runs a healthy
query, reproduces an old-index failure, diagnoses it from recorded evidence, and
restores the newer index for a new query. Core code lives in `src/rag_diag/`.

## Requirements

- Python 3.11+, CUDA-enabled PyTorch, Transformers and PyArrow.
- A local `BAAI/bge-small-en-v1.5` snapshot and an instruction model supported by
  Transformers. A 24GB GPU is recommended for a 7B BF16 model with short contexts.
- The HoH-QAs Parquet and its `manifest.json` containing a `sha256` checksum and
  dataset revision, stored outside Git. Never place reference answers in the
  operational database.

Install using your existing CUDA environment:

```sh
python -m pip install -e .
```

## Minimal loop

Prepare a few document groups. This creates separate operational sample and gold
reference files. The documented SEC tournament example is prioritized; remaining
documents are sampled with a fixed seed. A stable control question is derived from
the SEC evidence when both snapshots support it.

```sh
chronotrace prepare \
  --raw data/raw/hoh-qas/hoh_qas_240601_241201.parquet \
  --output local/sample --count 3 --seed 42

CUDA_VISIBLE_DEVICES=1 chronotrace demo \
  --sample local/sample/sample.json \
  --output local/runs/first-loop \
  --embedding-model /path/to/bge-small-en-v1.5 \
  --generation-model /path/to/instruction-model
```

Use a free GPU and a new output directory for each run. Commit changes and verify
that local and GPU checkouts have the same commit before executing. `demo` rejects
a dirty checkout. It records model-file SHA256s, data provenance, the sample hash,
seed, software versions, GPU, and commit in a manifest.

The run directory holds exact index manifests, encoded vectors, a SQLite evidence
database and a readable summary. Each query stores candidate IDs/scores/ranks,
actual context text, full prompt, model output, citations, timings and token counts.
Repair records retain the previous index and link to the subsequent rerun.

```sh
chronotrace inspect --database local/runs/first-loop/trace.sqlite3 --id RUN_ID
chronotrace inspect --database local/runs/first-loop/trace.sqlite3 --id diagnosis-RUN_ID
```

## Scope and data

- Retrieval uses a full GPU matrix and stable score sorting, with passage ID as
  the tie breaker. Blocked retrieval and performance benchmarking come later.
- Dates mean **observed snapshot dates**, not verified real-world effective dates.
  The context chooses the latest eligible snapshot for each document. The old
  index deliberately lacks the newer snapshot.
  The prompt treats supplied snapshots as the authoritative archive, with facts
  continuing until superseded by another supplied snapshot. This is a simulation
  convention, not a claim about real-world validity between captures.
- Questions carry a known document ID. Context selection keeps only that document's
  latest eligible candidate; all retrieval candidates remain recorded. Diagnosis checks its index membership,
  retrieval candidates and context against the version catalog. This is a small
  controlled prototype, not general open-domain factual verification. A healthy
  diagnosis means no version fault was detected, not that the answer is proven true.
- Gold references are only for independent evaluation; the demo and diagnosis do
  not load them. The first loop does not implement generation-fault diagnosis.
- Rollback is a replay using the retained `index-old.json` snapshot; automatic
  production index switching is outside this version.
- Source: [HoH-QAs](https://huggingface.co/datasets/russwest404/HoH-QAs),
  [ACL 2025 paper](https://aclanthology.org/2025.acl-long.301/).
  HoH contributions use Apache-2.0 where applicable; Wikipedia evidence retains
  its source terms (typically CC BY-SA 4.0). Preserve attribution and notices when
  redistributing evidence. Derived controls are marked in the reference file.
- [BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5): MIT; embedding
  uses query instructions, CLS pooling, normalization and FP32 storage.

Raw data, models, evaluation scripts and outputs remain ignored by Git. Remove a
specific run directory under `local/runs/` to clean its artifacts; keep raw data and
model snapshots for reuse. No service or background process is started by the CLI.

## Normal RAG baseline

Use a general Instruct model for evidence QA. The development smoke run uses
[`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct),
pinned to `aa8e72537993ba99e69dfaafa59ed015b17504d1` (Qwen Research license).
This fits the available shared GPU without changing the inference architecture.
The larger installed alternative is
[`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
(Apache-2.0), pinned to revision `a09a35458c702b33eeacc393d103063234e8bc28`.
It uses the existing Transformers client and official chat template; no new
inference dependency is needed. This is a compatibility-based starting choice,
not a measured claim that it outperforms the Coder model. Download to an ignored
local model directory and retain any shared Coder weights.

Freeze the data before model or prompt tuning:

```sh
chronotrace prepare-benchmark \
  --raw data/raw/hoh-qas/hoh_qas_240601_241201.parquet \
  --embedding-model local/models/bge-small-en-v1.5 \
  --output local/benchmark-v1 --count 200 --stable-count 40 --seed 42

chronotrace baseline \
  --sample local/benchmark-v1/development/sample.json \
  --output local/runs/instruct-smoke \
  --embedding-model local/models/bge-small-en-v1.5 \
  --generation-model local/models/Qwen2.5-3B-Instruct --limit 10
```

The benchmark takes 160 numeric changed-answer and 40 native stable-answer questions
from distinct documents and stratifies whole documents 80/20: 160 development
and 40 holdout questions. Sampling checks nonempty questions, snapshot order,
short answers (at most 60 characters), literal answer support in both evidence
versions and short evidence (at most 1200 characters and 512 BGE tokens).
The actual local embedding tokenizer checks both evidence and instructed queries;
its file checksum is frozen with the split. Changed answers and
evidence must have identical nonnumeric structure; stable evidence must be
identical across versions. This excludes obvious duration/start-date rewrites
and status changes hidden behind unchanged answer strings. These are extractive
support checks; question relevance and source accuracy still require review.
The encoder rejects input beyond 512 tokens instead of silently truncating it.

`split.json` freezes the seed, dataset identity, group membership, counts and
SHA256 of each sample/reference file. Existing benchmark directories cannot be
overwritten. `--exclude-doc-id ID` can be repeated for documents rejected during
pre-evaluation quality review; the exclusion list is saved in `split.json`.
Each split has separate operational samples and reference files;
question categories and gold answers appear only in references. Develop using
only `development/`; leave `holdout/` unopened until the final evaluation.
This narrow numeric-change subset is not representative of all HoH-QAs.
The original hand-inspected three-document demo remains separate and is not a
holdout. Splits define separate retrieval corpora; no cross-split distractors
are added in this document-scoped baseline.

`baseline` records only normal queries, without injected failures or repair
actions. `--limit` marks a small smoke run in its manifest and retains the whole
selected split's retrieval corpus. Omit it only when ready for the complete
baseline. The same evidence fields as `demo` are persisted, including full
prompts, context, citations, model fingerprints, token counts and timings.
References are never loaded by generation or diagnosis. Rule diagnosis still
detects version-chain problems only; generation correctness needs separate
evaluation. No held-out accuracy or repair benefit is claimed by a smoke run.
