"""Run the same saved FP32 vectors through exact retrieval under a CUDA budget."""

import gc
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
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
    # Deliberately independent of the GPU masking, selection and merging code.
    scores = (queries.double() @ index.vectors.double().T).tolist()
    return [sorted(((passage["id"], score) for passage, score in zip(index.passages, row)
                    if passage["snapshot_date"] <= as_of),
                   key=lambda pair: (-pair[1], pair[0]))[:k]
            for row, as_of in zip(scores, dates)]


def _settings(index: ExactIndex, batch: int, block_size: int | None) -> dict:
    rows, dimension = index.vectors.shape
    width = min(block_size or rows, rows)
    vector_bytes = width * dimension * 4
    scores_bytes = batch * width * 4
    return {"method": "full" if block_size is None else "blocked",
            "rows": rows, "query_batch": batch, "block_size": block_size,
            "working_block_rows": width, "host_document_vector_bytes": rows * dimension * 4,
            "full_score_matrix_bytes": batch * rows * 4, "working_score_matrix_bytes": scores_bytes,
            "estimated_minimum_cuda_bytes": vector_bytes + scores_bytes + batch * width
            + width * 4 + batch * (dimension + 1) * 4}


def _measure(index: ExactIndex, queries: torch.Tensor, dates: list[str], k: int,
             batch: int, block: int | None, repeats: int) -> tuple[dict, list]:
    offsets = [[(repeat * batch + offset) % len(dates) for offset in range(batch)]
               for repeat in range(repeats)]
    inputs = [(queries[rows], [dates[row] for row in rows]) for rows in offsets]
    for _ in range(3):
        index.search(*inputs[0], k, block_size=block)
    torch.cuda.reset_peak_memory_stats()
    trials = []
    for rows, (vectors, as_of) in zip(offsets, inputs):
        start = time.perf_counter()
        result = index.search(vectors, as_of, k, block_size=block)
        latency_ms = (time.perf_counter() - start) * 1000
        trials.append({"query_rows": rows, "latency_ms": latency_ms,
                       "top_k": [[(p["id"], p["score"]) for p in row]
                                 for row in result.candidates]})
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    profiles = [index.search(vectors, as_of, k, block_size=block, profile_cuda=True).cuda_ms
                for vectors, as_of in inputs[:5]]
    times = sorted(trial["latency_ms"] for trial in trials)
    return {"status": "ok", "trials": repeats, "queries": repeats * batch,
            "queries_per_second": repeats * batch * 1000 / sum(times),
            "p95_batch_ms": times[math.ceil(0.95 * repeats) - 1],
            "peak_allocated_bytes": peak, "peak_reserved_bytes": reserved,
            "phase_median_cuda_ms": {phase: statistics.median(p[phase] for p in profiles)
                                     for phase in profiles[0]},
            "profiled_batches": len(profiles), "trials_detail": trials,
            "phase_profiles": profiles}, [trial["top_k"] for trial in trials]


def _compare(trials: list, reference: list) -> dict:
    matching_ids = matching_scores = total = 0
    max_error = 0.0
    for actual_batch, expected_batch in zip(trials, reference, strict=True):
        for actual, expected in zip(actual_batch, expected_batch, strict=True):
            total += 1
            if [item[0] for item in actual] != [item[0] for item in expected]:
                continue
            matching_ids += 1
            max_error = max(max_error, max((abs(a[1] - b[1]) for a, b in zip(actual, expected)),
                                          default=0.0))
            matching_scores += all(abs(a[1] - b[1]) <= ATOL + RTOL * abs(b[1])
                                   for a, b in zip(actual, expected))
    return {"matching_ids": matching_ids, "matching_scores": matching_scores,
            "queries_compared": total, "max_abs_score_error_on_matching_ids": max_error}


def benchmark(sample_path: Path, output: Path, embedding_model: str, *, seed: int, k: int,
              query_batches: list[int], blocks: list[int], stress_rows: list[int],
              budget_mib: int, repeats: int) -> dict:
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
                "similarity": "FP32 dot product of normalized vectors, TF32 disabled",
                "date_policy": "exclude snapshots after each query date before top-k",
                "tie_policy": "ascending passage ID for equal computed scores",
                "atol": ATOL, "rtol": RTOL, "warmup_batches_per_setting": 3,
                "query_ids": [q["id"] for q in questions], "query_batches": query_batches,
                "requested_blocks": blocks, "stress_rows": stress_rows, "requested_repeats": repeats}
    vectors, queries = encode(passages, questions, embedding_model)
    torch.save({"documents": vectors, "queries": queries, "passage_ids": [p["id"] for p in passages],
                "question_ids": metadata["query_ids"]}, output / "vectors.pt")
    real = ExactIndex(vectors, passages)
    dates = [q["as_of"] for q in questions]
    stress_date = min(dates)
    oracle = _cpu_reference(real, queries, dates, k)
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
    try:
        store.put("manifest", "manifest", metadata)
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
            for batch in sorted(set(query_batches)):
                reference = reference_kind = None
                for block in [None, *sorted(set(blocks))]:
                    setting = _settings(index, batch, block)
                    setting_id = f"{version_id}-q{batch}-{block or 'full'}"
                    if setting["estimated_minimum_cuda_bytes"] > budget:
                        measured = {"status": "skipped_budget_estimate"}
                    else:
                        torch.cuda.empty_cache()
                        try:
                            measured, top_k = _measure(index, queries, dates, k, batch, block, repeats)
                        except torch.cuda.OutOfMemoryError:
                            measured = {"status": "allocator_out_of_memory"}
                        else:
                            if real_only:
                                reference_kind = "cpu_fp64"
                                reference = [[oracle[row] for row in trial["query_rows"]]
                                             for trial in measured["trials_detail"]]
                            measured["reference"] = reference_kind
                            if reference is not None:
                                measured.update(_compare(top_k, reference))
                            if reference is None:
                                reference, reference_kind = top_k, setting_id
                    store.put(setting_id, "retrieval_benchmark", {**setting, **measured}, version_id)
                    compact = {key: value for key, value in measured.items()
                               if key not in {"trials_detail", "phase_profiles"}}
                    settings.append({"id": setting_id, **setting, **compact})
                    print(json.dumps(settings[-1]), flush=True)
    finally:
        store.close()
        torch.cuda.empty_cache()
        torch.cuda.set_per_process_memory_fraction(previous_fraction, 0)
    summary = {"manifest": metadata, "settings": settings}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if any(row.get("matching_scores") != row.get("queries_compared") for row in settings):
        raise RuntimeError(f"Top-k verification failed. See {output / 'summary.json'}")
    return {"output": str(output), "settings": len(settings),
            "completed_settings": sum(row["status"] == "ok" for row in settings),
            "verified_settings": sum("queries_compared" in row for row in settings)}
