"""Batched exact dot-product retrieval with optional document streaming."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import date

import torch


@dataclass
class SearchResult:
    candidates: list[list[dict]]
    cuda_ms: dict[str, float]


class _CudaTimings:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.events = {phase: [] for phase in ("transfer", "compute", "merge")}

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


def _block_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Select by score, then by column. Resolve ties at the cutoff exactly."""
    if k == scores.shape[1]:
        columns = torch.argsort(scores, dim=1, descending=True, stable=True)
        return scores.gather(1, columns), columns

    values, columns = scores.topk(k + 1, dim=1)
    cutoff = values[:, k - 1]
    tied = cutoff.isfinite() & (cutoff == values[:, k])
    columns = columns[:, :k].contiguous()
    # topk may choose either member of a tie. Only sort full rows where that
    # choice can change which eligible passage survives the cutoff.
    if tied.any().item():
        tied_rows = torch.argsort(scores[tied], dim=1, descending=True, stable=True)
        columns[tied] = tied_rows[:, :k]
    columns = columns.sort(dim=1).values
    values = scores.gather(1, columns)
    order = torch.argsort(values, dim=1, descending=True, stable=True)
    return values.gather(1, order), columns.gather(1, order)


def _overlapped_blocks(vectors, dates, width, target, precision, timings):
    compute = torch.cuda.current_stream(target)
    transfer = torch.cuda.Stream(device=target)
    width = min(width, len(vectors))
    slots = min(2, (len(vectors) + width - 1) // width)
    host = [(torch.empty((width, vectors.shape[1]), dtype=precision, pin_memory=True),
             torch.empty(width, dtype=dates.dtype, pin_memory=True)) for _ in range(slots)]
    buffers = [(torch.empty_like(data, device=target), torch.empty_like(days, device=target))
               for data, days in host]
    ready = [torch.cuda.Event() for _ in host]
    consumed = [torch.cuda.Event() for _ in host]
    transfer.wait_stream(compute)

    def stage(start, slot):
        stop = min(start + width, len(vectors))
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

    staged = stage(0, 0)
    for number, start in enumerate(range(0, len(vectors), width)):
        slot = number % slots
        compute.wait_event(ready[slot])
        block, block_days = staged
        if start + width < len(vectors):
            staged = stage(start + width, (slot + 1) % slots)
        yield start, block, block_days
        consumed[slot].record(compute)


class ExactIndex:
    """Prepare one corpus in ID order, keeping document vectors in host memory.

    Use finite FP32 vectors. With normalized vectors the dot product is cosine
    similarity. Disable TF32 when comparing FP32 results across batch shapes.
    """

    def __init__(self, vectors: torch.Tensor, passages: list[dict]):
        if vectors.ndim != 2 or vectors.shape[0] != len(passages):
            raise ValueError("Expected one document vector per passage")
        if vectors.dtype != torch.float32:
            raise ValueError("Document vectors must be FP32")
        order = sorted(range(len(passages)), key=lambda row: passages[row]["id"])
        self.passages = [passages[row] for row in order]
        if len({passage["id"] for passage in self.passages}) != len(passages):
            raise ValueError("Passage IDs must be unique")
        vectors = vectors.detach().cpu()
        self.vectors = (vectors if order == list(range(len(passages)))
                        else vectors.index_select(0, torch.tensor(order)))
        self.unversioned = any(not p.get("snapshot_date") for p in self.passages)
        self.dates = torch.tensor([date.fromisoformat(passage["snapshot_date"]).toordinal() if passage.get("snapshot_date") else 0
                                   for passage in self.passages], dtype=torch.int32)

    @torch.inference_mode()
    def search(self, queries: torch.Tensor, as_of: list[str | None], k: int = 5, *,
               block_size: int | None = None, device: str = "cuda",
               profile_cuda: bool = False, overlap: bool = False,
               dtype: str = "fp32") -> SearchResult:
        """Return one ranked candidate list per query and optional CUDA timings."""
        if k < 1 or (block_size is not None and block_size < k):
            raise ValueError("Require k >= 1 and block size >= k")
        if (queries.ndim != 2 or queries.shape != (len(as_of), self.vectors.shape[1])
                or queries.dtype != torch.float32):
            raise ValueError("Expected one FP32 query vector and date per query")
        target = torch.device(device)
        if dtype not in ("fp32", "fp16"):
            raise ValueError("dtype must be fp32 or fp16")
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
        block_size = block_size or len(self.passages)
        timings = _CudaTimings(profile_cuda)

        def serial_blocks():
            for start in range(0, len(self.passages), block_size):
                stop = min(start + block_size, len(self.passages))
                with timings.measure("transfer"):
                    block = self.vectors[start:stop].to(precision).to(target, non_blocking=True)
                    block_dates = self.dates[start:stop].to(target, non_blocking=True)
                yield start, block, block_dates
                del block, block_dates

        with torch.cuda.device(target) if target.type == "cuda" else nullcontext():
            with timings.measure("transfer"):
                queries = queries.to(precision).to(target, non_blocking=True)
                dates = dates.to(target, non_blocking=True)
            best_scores = best_rows = None
            blocks = (_overlapped_blocks(self.vectors, self.dates, block_size, target, precision, timings)
                      if overlap else serial_blocks())
            for start, block, block_dates in blocks:
                with timings.measure("compute"):
                    scores = queries @ block.T
                    scores.masked_fill_(block_dates[None, :] > dates[:, None], -torch.inf)
                    local_scores, local_rows = _block_topk(scores, min(k, block.shape[0]))
                    local_rows.add_(start)
                del block, block_dates, scores
                if best_scores is None:
                    best_scores, best_rows = local_scores, local_rows
                else:
                    with timings.measure("merge"):
                        merged_scores = torch.cat((best_scores, local_scores), dim=1)
                        merged_rows = torch.cat((best_rows, local_rows), dim=1)
                        # Earlier blocks have smaller IDs, so a stable score sort
                        # preserves the same tie rule as local selection.
                        order = torch.argsort(merged_scores, dim=1, descending=True,
                                              stable=True)[:, :k]
                        best_scores = merged_scores.gather(1, order)
                        best_rows = merged_rows.gather(1, order)
            with timings.measure("transfer"):
                best_scores, best_rows = best_scores.cpu(), best_rows.cpu()
        elapsed = timings.milliseconds(target)
        candidates = []
        for scores, rows in zip(best_scores.tolist(), best_rows.tolist()):
            candidates.append([{**self.passages[row], "score": value, "rank": rank}
                               for rank, (row, value) in enumerate(zip(rows, scores), start=1)
                               if value != -torch.inf])
        return SearchResult(candidates, elapsed)
