"""Batched exact dot-product retrieval with optional document streaming."""

from contextlib import closing, contextmanager, nullcontext
from dataclasses import dataclass
from datetime import date
from threading import Lock

import torch


@dataclass
class SearchResult:
    candidates: list[list[dict]]
    cuda_ms: dict[str, float]
    blocks_total: int = 0
    blocks_skipped: int = 0
    rows_skipped: int = 0


class _CudaTimings:
    def __init__(self, enabled: bool, rerank: bool):
        self.enabled = enabled
        phases = ("transfer", "compute", "merge", "rerank") if rerank else ("transfer", "compute", "merge")
        self.events = {phase: [] for phase in phases}

    @contextmanager
    def measure(self, phase: str):
        if not self.enabled:
            yield
            return
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.events[phase].append((start, end))

    def milliseconds(self, device: torch.device) -> dict[str, float]:
        if not self.enabled:
            return {}
        torch.cuda.synchronize(device)
        return {phase: sum(start.elapsed_time(end) for start, end in events)
                for phase, events in self.events.items()}


def _block_topk(scores: torch.Tensor, k: int, id_rank: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
    """Select by score, then by passage ID rank (column order by default)."""
    if k == scores.shape[1]:
        if id_rank is None:
            columns = torch.argsort(scores, dim=1, descending=True, stable=True)
        else:
            by_id = id_rank.argsort()
            columns = by_id[scores[:, by_id].argsort(dim=1, descending=True, stable=True)]
        return scores.gather(1, columns), columns

    values, columns = scores.topk(k + 1, dim=1)
    cutoff = values[:, k - 1]
    tied = cutoff.isfinite() & (cutoff == values[:, k])
    columns = columns[:, :k].contiguous()
    # topk may choose either member of a tie. Only sort full rows where that
    # choice can change which eligible passage survives the cutoff.
    if tied.any().item():
        tied_scores = scores[tied]
        if id_rank is None:
            tied_columns = tied_scores.argsort(dim=1, descending=True, stable=True)
        else:
            by_id = id_rank.argsort()
            tied_columns = by_id[tied_scores[:, by_id].argsort(dim=1, descending=True, stable=True)]
        columns[tied] = tied_columns[:, :k]
    if id_rank is None:
        columns = columns.sort(dim=1).values
    else:
        columns = columns.gather(1, id_rank[columns].argsort(dim=1))
    values = scores.gather(1, columns)
    order = torch.argsort(values, dim=1, descending=True, stable=True)
    return values.gather(1, order), columns.gather(1, order)


def _staging_buffers(width, dimension, slots, precision, target):
    host = [(torch.empty((width, dimension), dtype=precision, pin_memory=True),
             torch.empty(width, dtype=torch.int32, pin_memory=True)) for _ in range(slots)]
    buffers = [(torch.empty_like(data, device=target), torch.empty_like(days, device=target))
               for data, days in host]
    return host, buffers


def _overlapped_blocks(vectors, dates, width, scanned_rows, target, staging, timings):
    compute = torch.cuda.current_stream(target)
    transfer = torch.cuda.Stream(device=target)
    host, buffers = staging
    slots = len(host)
    ready = [torch.cuda.Event() for _ in host]
    consumed = [torch.cuda.Event() for _ in host]
    transfer.wait_stream(compute)

    def stage(start, slot):
        stop = min(start + width, scanned_rows)
        count = stop - start
        data, days = host[slot]
        if start >= slots * width:
            ready[slot].synchronize()
        data[:count].copy_(vectors[start:stop])
        days[:count].copy_(dates[start:stop])
        block, block_days = buffers[slot]
        with torch.cuda.stream(transfer):
            if start >= slots * width:
                transfer.wait_event(consumed[slot])
            with timings.measure("transfer"):
                block[:count].copy_(data[:count], non_blocking=True)
                block_days[:count].copy_(days[:count], non_blocking=True)
            ready[slot].record()
        return block[:count], block_days[:count]

    try:
        staged = stage(0, 0)
        for number, start in enumerate(range(0, scanned_rows, width)):
            slot = number % slots
            compute.wait_event(ready[slot])
            block, block_days = staged
            if start + width < scanned_rows:
                staged = stage(start + width, (slot + 1) % slots)
            yield start, block, block_days
            consumed[slot].record(compute)
    except BaseException:
        # An interrupted search may leave a prefetched slot in flight.
        transfer.synchronize()
        compute.synchronize()
        raise


class ExactIndex:
    """Prepare one corpus in ID or snapshot order with host-resident FP32 vectors.

    Use finite FP32 vectors. With normalized vectors the dot product is cosine
    similarity. Disable TF32 when comparing FP32 results across batch shapes.
    """

    def __init__(self, vectors: torch.Tensor, passages: list[dict], *,
                 reuse_buffers: bool = True, sort_by: str = "id"):
        if vectors.ndim != 2 or vectors.shape[0] != len(passages):
            raise ValueError("Expected one document vector per passage")
        if vectors.dtype != torch.float32:
            raise ValueError("Document vectors must be FP32")
        if sort_by not in ("id", "date"):
            raise ValueError("sort_by must be id or date")
        days = [date.fromisoformat(p["snapshot_date"]).toordinal() if p.get("snapshot_date") else 0
                for p in passages]
        self.unversioned = 0 in days
        if sort_by == "date" and self.unversioned:
            raise ValueError("sort_by=date requires a valid snapshot_date on every passage")
        id_order = sorted(range(len(passages)), key=lambda row: passages[row]["id"])
        order = sorted(id_order, key=days.__getitem__) if sort_by == "date" else id_order
        self.passages = [passages[row] for row in order]
        if len({passage["id"] for passage in self.passages}) != len(passages):
            raise ValueError("Passage IDs must be unique")
        vectors = vectors.detach().cpu()
        self.vectors = (vectors if order == list(range(len(passages)))
                        else vectors.index_select(0, torch.tensor(order)))
        self.dates = torch.tensor([days[row] for row in order], dtype=torch.int32)
        self.id_rank = torch.arange(len(passages))
        if sort_by == "date":
            ranks = {row: rank for rank, row in enumerate(id_order)}
            self.id_rank = torch.tensor([ranks[row] for row in order], dtype=torch.int64)
        self.sort_by = sort_by
        self.reuse_buffers = reuse_buffers
        self._buffers = {}
        self._buffer_lock = Lock()

    def clear_buffers(self) -> None:
        """Release references to persistent staging tensors after active searches."""
        with self._buffer_lock:
            self._buffers.clear()

    def _staging(self, width, precision, target):
        key = (width, precision, target)
        if self.reuse_buffers and key in self._buffers:
            return self._buffers[key]
        slots = 1 if width == len(self.passages) else 2
        staging = _staging_buffers(width, self.vectors.shape[1], slots, precision, target)
        if self.reuse_buffers:
            self._buffers[key] = staging
        return staging

    def _rerank(self, queries, coarse_scores, rows, k, target):
        query_rows, slots = coarse_scores.isfinite().nonzero(as_tuple=True)
        selected = rows[query_rows, slots]
        documents = self.vectors[selected].to(target)
        query_vectors = queries.to(target).index_select(0, query_rows.to(target))
        # Elementwise FP32 product and reduction do not use TF32 matmul.
        exact = documents.mul_(query_vectors).sum(dim=1)
        scores = torch.full_like(coarse_scores, -torch.inf, dtype=torch.float32)
        scores[query_rows, slots] = exact.cpu()
        by_id = self.id_rank[rows].argsort(dim=1)
        ordered = scores.gather(1, by_id).argsort(dim=1, descending=True, stable=True)
        top = by_id.gather(1, ordered[:, :k])
        return scores.gather(1, top), rows.gather(1, top)

    @torch.inference_mode()
    def search(self, queries: torch.Tensor, as_of: list[str | None], k: int = 5, *,
               block_size: int | None = None, device: str = "cuda",
               profile_cuda: bool = False, overlap: bool = False,
               dtype: str = "fp32", rerank_pool: int | None = None) -> SearchResult:
        """Return one ranked candidate list per query and optional CUDA timings."""
        if k < 1 or (block_size is not None and block_size < k):
            raise ValueError("Require k >= 1 and block size >= k")
        if (queries.ndim != 2 or queries.shape != (len(as_of), self.vectors.shape[1])
                or queries.dtype != torch.float32):
            raise ValueError("Expected one FP32 query vector and date per query")
        target = torch.device(device)
        if dtype not in ("fp32", "fp16"):
            raise ValueError("dtype must be fp32 or fp16")
        if rerank_pool is not None and (dtype != "fp16" or rerank_pool < min(k, len(self.passages))
                                       or rerank_pool < 1):
            raise ValueError("rerank_pool requires fp16 and enough candidates for top-k")
        if overlap and (target.type != "cuda" or block_size is None):
            raise ValueError("overlap requires CUDA and a block size")
        precision = torch.float32 if dtype == "fp32" else torch.float16
        if profile_cuda and target.type != "cuda":
            raise ValueError("CUDA timings require a CUDA device")
        if not self.passages or not as_of:
            return SearchResult([[] for _ in as_of], {})
        if self.unversioned and any(value is not None for value in as_of):
            raise ValueError("Cannot apply date filtering to passages with unspecified versions")
        dates = torch.tensor([date.fromisoformat(value).toordinal() if value is not None else date.max.toordinal() for value in as_of],
                             dtype=torch.int32)
        block_size = min(block_size or len(self.passages), len(self.passages))
        pool = min(rerank_pool or k, len(self.passages))
        if rerank_pool is not None and target.type == "cuda":
            overlap = True
        if overlap and target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        timings = _CudaTimings(profile_cuda, rerank_pool is not None)
        rows_total = len(self.passages)
        blocks_total = (rows_total + block_size - 1) // block_size
        blocks_scanned = blocks_total
        if self.sort_by == "date":
            blocks_scanned = int(torch.searchsorted(self.dates[::block_size].contiguous(),
                                                    dates.max(), right=True))
        scanned_rows = min(rows_total, blocks_scanned * block_size)
        counters = (blocks_total, blocks_total - blocks_scanned, rows_total - scanned_rows)
        if not scanned_rows:
            elapsed = dict.fromkeys(timings.events, 0.0) if profile_cuda else {}
            return SearchResult([[] for _ in as_of], elapsed, *counters)

        def serial_blocks():
            for start in range(0, scanned_rows, block_size):
                stop = min(start + block_size, scanned_rows)
                with timings.measure("transfer"):
                    block = self.vectors[start:stop].to(precision).to(target, non_blocking=True)
                    block_dates = self.dates[start:stop].to(target, non_blocking=True)
                yield start, block, block_dates
                del block, block_dates

        device_context = torch.cuda.device(target) if target.type == "cuda" else nullcontext()
        with (self._buffer_lock if overlap and self.reuse_buffers else nullcontext()), device_context:
            with timings.measure("transfer"):
                scan_queries = queries.to(precision).to(target, non_blocking=True)
                dates = dates.to(target, non_blocking=True)
                id_rank = (self.id_rank[:scanned_rows].to(target, non_blocking=True)
                           if self.sort_by == "date" else None)
            best_scores = best_rows = None
            blocks = (_overlapped_blocks(self.vectors, self.dates, block_size, scanned_rows,
                                         target, self._staging(block_size, precision, target), timings)
                      if overlap else serial_blocks())
            with closing(blocks):
                for start, block, block_dates in blocks:
                    with timings.measure("compute"):
                        scores = scan_queries @ block.T
                        scores.masked_fill_(block_dates[None, :] > dates[:, None], -torch.inf)
                        rank = None if id_rank is None else id_rank[start:start + len(block)]
                        local_scores, local_rows = _block_topk(scores, min(pool, len(block)), rank)
                        local_rows.add_(start)
                    del block, block_dates, scores
                    if best_scores is None:
                        best_scores, best_rows = local_scores, local_rows
                    else:
                        with timings.measure("merge"):
                            merged_scores = torch.cat((best_scores, local_scores), dim=1)
                            merged_rows = torch.cat((best_rows, local_rows), dim=1)
                            if id_rank is not None:
                                by_id = id_rank[merged_rows].argsort(dim=1)
                                merged_rows = merged_rows.gather(1, by_id)
                                merged_scores = merged_scores.gather(1, by_id)
                            order = merged_scores.argsort(dim=1, descending=True, stable=True)[:, :pool]
                            best_scores = merged_scores.gather(1, order)
                            best_rows = merged_rows.gather(1, order)
            with timings.measure("transfer"):
                best_scores, best_rows = best_scores.cpu(), best_rows.cpu()
            if rerank_pool is not None:
                with timings.measure("rerank"):
                    best_scores, best_rows = self._rerank(queries, best_scores, best_rows, k, target)
        elapsed = timings.milliseconds(target)
        candidates = []
        for scores, rows in zip(best_scores.tolist(), best_rows.tolist()):
            candidates.append([{**self.passages[row], "score": value, "rank": rank}
                               for rank, (row, value) in enumerate(zip(rows, scores), start=1)
                               if value != -torch.inf])
        return SearchResult(candidates, elapsed, *counters)
