"""Run the same saved FP32 vectors through exact retrieval under a CUDA budget."""

import gc
from bisect import bisect_left
import hashlib
from datetime import date
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time

import torch

from rag_diag.embedding.encoder import encode
from rag_diag.retrieval.exact import ExactIndex
from rag_diag.storage.database import Store
from rag_diag.trace.replay import fingerprint


ATOL = 1e-6
RTOL = 1e-5
MIB = 1024 ** 2


def _cpu_reference(index: ExactIndex, queries: torch.Tensor,
                   dates: list[str], k: int) -> list[list[tuple]]:
    # Stable sorting in passage ID order is independent of the GPU selection.
    document_dates = torch.tensor([date.fromisoformat(p["snapshot_date"]).toordinal()
                                   for p in index.passages])
    documents = index.vectors.double()
    reference = []
    for start in range(0, len(dates), 8):
        as_of = torch.tensor([date.fromisoformat(day).toordinal() for day in dates[start:start + 8]])
        scores = queries[start:start + 8].double() @ documents.T
        scores.masked_fill_(document_dates[None, :] > as_of[:, None], -torch.inf)
        rows = scores.argsort(dim=1, descending=True, stable=True)[:, :k]
        reference.extend([(index.passages[row]["id"], score)
                          for row, score in zip(ids, values) if math.isfinite(score)]
                         for ids, values in zip(rows.tolist(), scores.gather(1, rows).tolist()))
    return reference


METHODS = {"full": ("fp32", False), "blocked-serial": ("fp32", False),
           "blocked-overlap": ("fp32", True), "blocked-fp16": ("fp16", False),
           "blocked-overlap-nocache": ("fp32", True), "blocked-overlap-reuse": ("fp32", True),
           "two-stage-fp16-rerank": ("fp16", True), "temporal-pruned-overlap": ("fp32", True)}
LEGACY_METHODS = ("full", "blocked-serial", "blocked-overlap", "blocked-fp16")
BENCHMARK_METHODS = tuple(method for method in METHODS if method != "temporal-pruned-overlap")


def _settings(index: ExactIndex, batch: int, block_size: int | None,
              method: str, working_block: int | None, rerank_pool: int | None) -> dict:
    rows, dimension = index.vectors.shape
    width = min(working_block or rows, rows)
    dtype, overlap = METHODS[method]
    element_bytes = 4 if dtype == "fp32" else 2
    buffers = 2 if overlap and rows > width else 1
    vector_bytes = width * dimension * element_bytes * buffers
    date_bytes = width * 4 * buffers
    scores_bytes = batch * width * element_bytes
    rank_bytes = rows * 8 if index.sort_by == "date" else 0
    staging_bytes = vector_bytes + date_bytes
    scan_bytes = staging_bytes + rank_bytes + scores_bytes + batch * width
    scan_query_bytes = batch * (dimension * element_bytes + 4)
    # The FP32 rerank materializes a document and query vector per candidate.
    rerank_bytes = (batch * (2 * rerank_pool + 1) * dimension * 4 if rerank_pool else 0)
    return {"method": method, "dtype": dtype, "overlap": overlap,
            "rows": rows, "query_batch": batch, "block_size": block_size,
            "reuse_buffers": overlap and index.reuse_buffers, "sort_by": index.sort_by,
            "rerank_pool": rerank_pool, "fp32_rerank_working_vector_bytes": rerank_bytes,
            "working_block_rows": width, "device_block_buffers": buffers,
            "host_document_vector_bytes": rows * dimension * 4,
            "working_document_vector_bytes": vector_bytes, "working_document_date_bytes": date_bytes,
            "working_id_rank_bytes_upper_bound": rank_bytes,
            "pinned_host_bytes": staging_bytes if overlap else 0,
            "persistent_cuda_staging_bytes": staging_bytes if overlap and index.reuse_buffers else 0,
            "full_score_matrix_bytes": batch * rows * element_bytes,
            "working_score_matrix_bytes": scores_bytes,
            "estimated_minimum_cuda_bytes": scan_query_bytes + (max(scan_bytes, rerank_bytes + staging_bytes)
                                                                if rerank_pool else scan_bytes)}


def _measure(index: ExactIndex, queries: torch.Tensor, dates: list[str], k: int,
             batch: int, block: int | None, repeats: int, method: str,
             rerank_pool: int | None, query_indices: list[int]) -> tuple[dict, list]:
    dtype, overlap = METHODS[method]
    options = dict(block_size=block, dtype=dtype, overlap=overlap, rerank_pool=rerank_pool)
    offsets = [[query_indices[(repeat * batch + offset) % len(query_indices)] for offset in range(batch)]
               for repeat in range(repeats)]
    inputs = [(queries[rows], [dates[row] for row in rows]) for rows in offsets]
    for _ in range(3):
        index.search(*inputs[0], k, **options)
    torch.cuda.reset_peak_memory_stats()
    warm_cuda_bytes = torch.cuda.memory_allocated()
    trials = []
    for rows, (vectors, as_of) in zip(offsets, inputs):
        start = time.perf_counter()
        result = index.search(vectors, as_of, k, **options)
        latency_ms = (time.perf_counter() - start) * 1000
        trials.append({"query_rows": rows, "latency_ms": latency_ms,
                       "blocks_total": result.blocks_total, "blocks_skipped": result.blocks_skipped,
                       "rows_skipped": result.rows_skipped,
                       "top_k": [[(p["id"], p["score"]) for p in row]
                                 for row in result.candidates]})
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    profiles = []
    for vectors, as_of in inputs[:5]:
        start = time.perf_counter()
        phases = index.search(vectors, as_of, k, profile_cuda=True, **options).cuda_ms
        profiles.append({**phases, "end_to_end": (time.perf_counter() - start) * 1000})
    transfer_fraction = statistics.median(p["transfer"] / p["end_to_end"] for p in profiles)
    times = sorted(trial["latency_ms"] for trial in trials)
    blocks_total = sum(t["blocks_total"] for t in trials)
    blocks_skipped = sum(t["blocks_skipped"] for t in trials)
    return {"status": "ok", "trials": repeats, "queries": repeats * batch,
            "queries_per_second": repeats * batch * 1000 / sum(times),
            "p95_batch_ms": times[math.ceil(0.95 * repeats) - 1],
            "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved,
            "warm_allocated_bytes": warm_cuda_bytes, "blocks_total": blocks_total,
            "blocks_skipped": blocks_skipped, "block_skip_ratio": blocks_skipped / blocks_total,
            "rows_skipped": sum(t["rows_skipped"] for t in trials),
            "transfer_to_profiled_end_to_end_ratio": transfer_fraction,
            "phase_median_ms": {phase: statistics.median(p[phase] for p in profiles)
                                     for phase in profiles[0]},
            "profiled_batches": len(profiles), "trials_detail": trials,
            "phase_profiles": profiles}, [trial["top_k"] for trial in trials]


def _compare(trials: list, query_rows: list, reference: list, score_for_id) -> dict:
    matching_ids = matching_scores = total = scored_pairs = 0
    max_error = 0.0
    for actual_batch, rows in zip(trials, query_rows, strict=True):
        for actual, row in zip(actual_batch, rows, strict=True):
            expected = reference[row]
            total += 1
            same_ids = [pair[0] for pair in actual] == [pair[0] for pair in expected]
            matching_ids += same_ids
            known = dict(expected)
            errors = []
            for passage_id, actual_score in actual:
                expected_score = known.get(passage_id)
                if expected_score is None:
                    expected_score = score_for_id(row, passage_id)
                errors.append((abs(actual_score - expected_score), expected_score))
            scored_pairs += len(errors)
            max_error = max(max_error, max((error for error, _ in errors), default=0.0))
            matching_scores += same_ids and all(error <= ATOL + RTOL * abs(score)
                                               for error, score in errors)
    return {"matching_ids": matching_ids, "matching_scores": matching_scores,
            "queries_compared": total, "top_k_id_agreement": matching_ids / total,
            "scores_compared": scored_pairs, "max_abs_score_error": max_error,
            "reference": "cpu_fp64"}


def benchmark(sample_path: Path, output: Path, embedding_model: str, *, seed: int, k: int,
              query_batches: list[int], blocks: list[int], stress_rows: list[int],
              budget_mib: int, repeats: int, methods: list[str] | None = None,
              rerank_pool: int | None = None, temporal_rows: int | None = None) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("GPU retrieval benchmark requires CUDA")
    if (k < 1 or repeats < 1 or budget_mib < 1 or not query_batches or not blocks
            or min(query_batches) < 1 or min(blocks) < k):
        raise ValueError("Require positive batches, budget, repetitions and k, with block size >= k")
    sample_bytes = sample_path.read_bytes()
    sample = json.loads(sample_bytes)
    passages, questions = sample["passages"], sample["questions"]
    if not passages or max(query_batches) > len(questions):
        raise ValueError("Sample needs passages and enough questions for the largest batch")
    if any(rows <= len(passages) for rows in stress_rows):
        raise ValueError("Each stress corpus size must exceed the sample corpus size")
    if methods is not None and (not methods or any(method not in BENCHMARK_METHODS for method in methods)):
        raise ValueError("Select at least one supported benchmark method")
    if rerank_pool is not None and rerank_pool < k:
        raise ValueError("Benchmark rerank_pool must be at least k")
    if temporal_rows is not None and temporal_rows not in stress_rows:
        raise ValueError("Temporal rows must match a configured stress corpus size")
    dates = [q["as_of"] for q in questions]
    cohorts = {}
    if temporal_rows is not None:
        months = sorted({day[:7] for day in dates})
        if len(months) < 3 or len({p["snapshot_date"][:7] for p in passages}) < 3:
            raise ValueError("Temporal benchmark requires at least three real snapshot and query months")
        for i, label in enumerate(("early", "middle", "late")):
            included = set(months[i * len(months) // 3:(i + 1) * len(months) // 3])
            cohorts[label] = [row for row, day in enumerate(dates) if day[:7] in included]
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("Commit and synchronize core code before benchmarking")
    gpu = torch.cuda.get_device_properties(0)
    budget = budget_mib * MIB
    free, total = torch.cuda.mem_get_info(0)
    if budget > free:
        raise ValueError("Requested work budget exceeds current free CUDA memory")
    output.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    metadata = {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "git_branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
                "dataset": sample["dataset"], "sample_sha256": hashlib.sha256(sample_bytes).hexdigest(),
                "split": sample.get("split", "legacy-demo"), "seed": seed, "k": k,
                "embedding_model": fingerprint(embedding_model), "torch_version": torch.__version__,
                "transformers_version": version("transformers"), "cuda_version": torch.version.cuda,
                "gpu": gpu.name, "gpu_uuid": str(getattr(gpu, "uuid", "unknown")),
                "gpu_total_bytes": total, "gpu_free_bytes_at_start": free, "budget_bytes": budget,
                "similarity": "Dot product of normalized vectors, TF32 disabled for FP32",
                "phase_policy": "CUDA event durations may overlap; end_to_end is host wall time",
                "date_policy": "exclude snapshots after each query date before top-k",
                "tie_policy": "ascending passage ID for equal computed scores",
                "atol": ATOL, "rtol": RTOL, "warmup_batches_per_setting": 3,
                "query_ids": [q["id"] for q in questions], "query_batches": query_batches,
                "requested_blocks": blocks, "stress_rows": stress_rows, "requested_repeats": repeats,
                "methods": list(LEGACY_METHODS) if methods is None else methods,
                "fixed_block_sizes": methods is not None, "rerank_pool_requested": rerank_pool,
                "temporal_rows": temporal_rows,
                "temporal_cohorts": {label: {"query_rows": rows, "min_as_of": min(dates[r] for r in rows),
                                             "max_as_of": max(dates[r] for r in rows)}
                                     for label, rows in cohorts.items()}}
    vectors, queries = encode(passages, questions, embedding_model)
    torch.save({"documents": vectors, "queries": queries, "passage_ids": [p["id"] for p in passages],
                "question_ids": metadata["query_ids"]}, output / "vectors.pt")
    real = ExactIndex(vectors, passages)
    stress_date = min(dates)
    extra_count = max(stress_rows, default=len(passages)) - len(passages)
    if extra_count:
        rng = torch.Generator().manual_seed(seed)
        extra = torch.randn(extra_count, vectors.shape[1], generator=rng)
        extra.div_(extra.norm(dim=1, keepdim=True))
        torch.save(extra, output / "stress-vectors.pt")
    gc.collect()
    torch.cuda.empty_cache()
    previous_fraction = (torch.cuda.get_per_process_memory_fraction(0)
                         if hasattr(torch.cuda, "get_per_process_memory_fraction") else 1.0)
    torch.cuda.set_per_process_memory_fraction(budget / total, 0)
    store = Store(output / "trace.sqlite3")
    settings = []

    def run_configurations(index, version_id, configurations, *, cohort=None, reference_index=None):
        reference_index = index if reference_index is None else reference_index
        reference = _cpu_reference(reference_index, queries, dates, k)
        passage_ids = [p["id"] for p in reference_index.passages]
        extra_scores = {}

        def score_for_id(query_row, passage_id):
            key = (query_row, passage_id)
            if key not in extra_scores:
                vector_row = bisect_left(passage_ids, passage_id)
                extra_scores[key] = torch.dot(queries[query_row].double(),
                                              reference_index.vectors[vector_row].double()).item()
            return extra_scores[key]

        query_sets = {None: list(range(len(dates)))} if cohort is None else cohort
        for label, query_indices in query_sets.items():
            for batch in sorted(set(query_batches)):
                for method, block in configurations:
                    width = block
                    pool = (min(len(index.passages), rerank_pool or max(64, 8 * k))
                            if method == "two-stage-fp16-rerank" else None)
                    index.reuse_buffers = method in (
                        "blocked-overlap-reuse", "two-stage-fp16-rerank", "temporal-pruned-overlap")
                    if label is not None:
                        index.reuse_buffers = True
                    attempts = []
                    setting = _settings(index, batch, block, method, width, pool)
                    suffix = f"-{label}" if label else ""
                    setting_id = f"{version_id}-q{batch}-{method}-{block or 'all'}{suffix}"
                    while True:
                        if setting["estimated_minimum_cuda_bytes"] > budget:
                            measured = {"status": "skipped_budget_estimate"}
                        else:
                            torch.cuda.empty_cache()
                            torch.cuda.reset_peak_memory_stats()
                            try:
                                measured, top_k = _measure(index, queries, dates, k, batch, width,
                                                           repeats, method, pool, query_indices)
                            except torch.cuda.OutOfMemoryError:
                                measured = {"status": "allocator_out_of_memory",
                                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                            "peak_reserved_bytes": torch.cuda.max_memory_reserved()}
                            else:
                                measured.update(_compare(top_k, [trial["query_rows"] for trial in
                                                        measured["trials_detail"]], reference, score_for_id))
                            finally:
                                index.clear_buffers()
                            if measured["status"] == "ok":
                                break
                        attempts.append({"block_rows": setting["working_block_rows"],
                                         "estimated_minimum_cuda_bytes": setting["estimated_minimum_cuda_bytes"],
                                         **measured})
                        if methods is not None or label is not None or width is None or setting["working_block_rows"] <= k:
                            break
                        width = max(k, setting["working_block_rows"] // 2)
                        setting = _settings(index, batch, block, method, width, pool)
                    measured["budget_attempts"] = attempts
                    if label is not None:
                        setting["temporal_cohort"] = label
                    store.put(setting_id, "retrieval_benchmark", {**setting, **measured}, version_id)
                    compact = {key: value for key, value in measured.items()
                               if key not in {"trials_detail", "phase_profiles"}}
                    settings.append({"id": setting_id, **setting, **compact})
                    print(json.dumps(settings[-1]), flush=True)

    try:
        store.put("manifest", "manifest", metadata)
        selected_methods = LEGACY_METHODS if methods is None else list(dict.fromkeys(methods))
        configurations = ([("full", None)] if "full" in selected_methods else [])
        configurations += [(method, block) for method in selected_methods if method != "full"
                           for block in sorted(set(blocks))]
        for size in [len(passages), *sorted(set(stress_rows))]:
            real_only = size == len(passages)
            if real_only:
                index = real
            else:
                count = size - len(passages)
                added = [{"id": f"stress-{row:09}", "snapshot_date": stress_date}
                         for row in range(count)]
                index = ExactIndex(torch.cat((vectors, extra[:count])), passages + added)
            version_id = f"index-{size}"
            index_meta = {"rows": size, "dimensions": vectors.shape[1],
                          "real_rows": len(passages), "synthetic_rows": size - len(passages),
                          "document_vector_file": "vectors.pt",
                          "stress_vector_file": None if real_only else "stress-vectors.pt",
                          "stress_date": None if real_only else stress_date,
                          "sorted_vector_sha256": hashlib.sha256(
                              memoryview(index.vectors.contiguous().numpy()).cast("B")).hexdigest()}
            store.put(version_id, "index", index_meta, "manifest")
            run_configurations(index, version_id, configurations)
            if size == temporal_rows:
                real_days = [p["snapshot_date"] for p in passages]
                synthetic_days = [real_days[row % len(real_days)] for row in range(count)]
                random.Random(seed).shuffle(synthetic_days)
                stress_days = {p["id"]: day for p, day in zip(added, synthetic_days, strict=True)}
                temporal_passages = [{**p, "snapshot_date": stress_days[p["id"]]} if p["id"] in stress_days else p
                                     for p in index.passages]
                temporal_indexes = {sort_by: ExactIndex(index.vectors, temporal_passages, sort_by=sort_by)
                                    for sort_by in ("id", "date")}
                for sort_by, temporal_index in temporal_indexes.items():
                    temporal_id = f"{version_id}-temporal-{sort_by}"
                    store.put(temporal_id, "index", {
                        **index_meta, "sort_by": sort_by, "stress_date": None,
                        "stress_date_policy": "cycle frozen passage dates and shuffle with manifest seed",
                        "sorted_date_sha256": hashlib.sha256(
                            memoryview(temporal_index.dates.numpy()).cast("B")).hexdigest(),
                        "sorted_vector_sha256": hashlib.sha256(
                            memoryview(temporal_index.vectors.numpy()).cast("B")).hexdigest(),
                    }, "manifest")
                    method = "temporal-pruned-overlap" if sort_by == "date" else "blocked-overlap-reuse"
                    run_configurations(temporal_index, temporal_id,
                                       [(method, block) for block in sorted(set(blocks))],
                                       cohort=cohorts, reference_index=temporal_indexes["id"])
    finally:
        store.close()
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(previous_fraction, 0)
    summary = {"manifest": metadata, "settings": settings}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if any(row["dtype"] == "fp32" and row["status"] == "ok" and
           row["matching_scores"] != row["queries_compared"] for row in settings):
        raise RuntimeError(f"Top-k verification failed. See {output / 'summary.json'}")
    return {"output": str(output), "settings": len(settings),
            "completed_settings": sum(row["status"] == "ok" for row in settings),
            "verified_settings": sum("queries_compared" in row for row in settings)}


def benchmark_e2e(source: Path, sample: Path, question_id: str, output: Path,
                  generation_model: str, block_size: int, *, verifier_model=None,
                  support_threshold=0.8) -> dict:
    """Compare search implementations on the same snapshots and trace stale answers."""
    from rag_diag.diagnosis.root_cause import diagnose
    from rag_diag.faults.replay import load
    from rag_diag.generation.client import Generator
    from rag_diag.generation.prompts import STALE_BIAS
    from rag_diag.retrieval.full_matrix import select_context

    if not torch.cuda.is_available():
        raise RuntimeError("End-to-end retrieval check requires CUDA")
    catalog, questions, queries, docs, provenance = load(source, sample)
    question = questions[question_id]
    k = provenance["k"]
    if block_size < k:
        raise ValueError("Block size must be at least k")
    applicable = sorted((p for p in catalog if p["doc_id"] == question["doc_id"] and
                         p["snapshot_date"] <= question["as_of"]), key=lambda p: p["snapshot_date"])
    if len(applicable) < 2:
        raise ValueError("The check requires at least two applicable snapshots")
    previous, current = applicable[-2:]
    retained = [i for i, p in enumerate(catalog) if p["id"] != current["id"]]
    indexes = {"new": ExactIndex(docs, catalog),
               "old": ExactIndex(docs[retained], [catalog[i] for i in retained])}
    torch.set_float32_matmul_precision("highest")
    query = queries[question_id].unsqueeze(0)
    as_of = [question["as_of"]]
    comparisons = {}
    contexts = {}
    for name, index in indexes.items():
        full = index.search(query, as_of, k).candidates[0]
        blocked = index.search(query, as_of, k, block_size=block_size, overlap=True).candidates[0]
        ranked = [(p["id"], p["score"]) for p in full]
        measured = [(p["id"], p["score"]) for p in blocked]
        positions = {p["id"]: i for i, p in enumerate(index.passages)}
        comparisons[name] = _compare([[measured]], [[0]], [ranked], lambda _, pid:
                                     torch.dot(query[0].double(),
                                               index.vectors[positions[pid]].double()).item())
        comparisons[name].update(reference="full_gpu_fp32", full=full, blocked=blocked)
        contexts[name] = select_context(blocked, index.passages, as_of[0], question["doc_id"])

    manifest = {**provenance, "git_commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(),
        "generation_model": fingerprint(generation_model), "block_size": block_size,
        "question": question, "previous_passage": previous, "current_passage": current}
    if verifier_model:
        manifest["verifier"] = {"model": fingerprint(verifier_model), "version": "question-support-v2",
                                "support_threshold": support_threshold}
    generator = Generator(generation_model, verifier_model=verifier_model,
                          support_threshold=support_threshold)
    output.mkdir(parents=True, exist_ok=False)
    store = Store(output / "trace.sqlite3")
    runs = {}
    try:
        store.put("manifest", "manifest", manifest)
        store.put("catalog", "catalog", {"passages": catalog}, "manifest")
        for name, index in indexes.items():
            store.put(name, "index", {"passages": index.passages}, "manifest")
        controls = [("healthy", "new", contexts["new"], {}),
                    ("stale_index", "old", contexts["old"], {}),
                    ("prompt_regression", "new", contexts["new"],
                     {"prompt_version": STALE_BIAS, "previous": previous})]
        if previous["id"] in {p["id"] for p in comparisons["new"]["blocked"]}:
            controls.append(("context_omission", "new", [previous], {}))
        for stage, name, context, options in controls:
            evidence = {"question": question, "index_version": name, "catalog_id": "catalog",
                        "index_passage_ids": [p["id"] for p in indexes[name].passages],
                        "candidates": comparisons[name]["blocked"], "context": context,
                        **generator.answer(question, context, **options)}
            store.put(stage, "run", evidence, name)
            check = None
            if generator.verifier and any(p["id"] == current["id"] for p in context):
                check = generator.verifier(question, current, evidence["answer"])
                store.put("verification-" + stage, "answer_verification", check, stage)
            diagnosis = diagnose(evidence, catalog, semantic_result=check)
            store.put("diagnosis-" + stage, "diagnosis", diagnosis, stage)
            runs[stage] = {"answer": evidence["answer"], "citations": evidence["cited_passage_ids"],
                           "context": [p["id"] for p in context], "diagnosis": diagnosis}
    finally:
        store.close()
    result = {"manifest": manifest, "comparisons": comparisons, "runs": runs}
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if any(row["matching_scores"] != 1 for row in comparisons.values()):
        raise RuntimeError(f"Full and blocked retrieval differ. See {output / 'summary.json'}")
    return {"output": str(output), "comparisons_passed": len(comparisons), "runs": runs}
