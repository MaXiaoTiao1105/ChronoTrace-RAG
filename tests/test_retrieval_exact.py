"""Exercise ExactIndex validation, precision, and deterministic ordering."""

import pytest

torch = pytest.importorskip("torch")

from rag_diag.retrieval.exact import ExactIndex


@pytest.fixture
def corpus():
    ids = ["e", "b", "a", "d", "c", "future"]
    values = [[1.0], [1.0], [1.0], [1.0001], [1.0], [5.0]]
    passages = [{"id": item, "snapshot_date": "2026-01-01" if item != "future" else "2026-02-01"}
                for item in ids]
    return ExactIndex(torch.tensor(values, dtype=torch.float32), passages)


@pytest.mark.parametrize(("options", "error"), [
    ({"dtype": "bf16"}, "dtype must be fp32 or fp16"),
    ({"dtype": torch.float16}, "dtype must be fp32 or fp16"),
    ({"device": "cpu", "block_size": 2, "overlap": True}, "overlap requires CUDA and a block size"),
    ({"device": "cuda", "overlap": True}, "overlap requires CUDA and a block size"),
    ({"block_size": 1}, "block size >= k"),
])
def test_search_rejects_invalid_options(corpus, options, error):
    with pytest.raises(ValueError, match=error):
        corpus.search(torch.ones((1, 1)), ["2026-01-01"], k=2, **({"device": "cpu"} | options))


@pytest.mark.parametrize(("dtype", "top"), [("fp32", ["d", "a"]), ("fp16", ["a", "b"])])
@pytest.mark.parametrize("block_size", [None, 2, 3])
def test_precision_and_ties_on_cpu(corpus, dtype, top, block_size):
    queries = torch.ones((3, 1), dtype=torch.float32)
    for _ in range(2):
        result = corpus.search(queries, ["2026-01-01", "2025-12-31", None], k=2, device="cpu",
                               dtype=dtype, block_size=block_size)
        assert [[p["id"] for p in row] for row in result.candidates] == [top, [], ["future", top[0]]]
        assert [p["rank"] for p in result.candidates[0]] == [1, 2]
        assert [p["score"] for p in result.candidates[0]] == pytest.approx(
            [1.0001, 1.0] if dtype == "fp32" else [1.0, 1.0])
        assert result.cuda_ms == {}


@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
def test_k_can_exceed_eligible_corpus(corpus, dtype):
    rows = corpus.search(torch.ones((1, 1)), ["2026-01-01"], k=8, device="cpu", dtype=dtype).candidates[0]
    assert len(rows) == 5
    assert [p["rank"] for p in rows] == [1, 2, 3, 4, 5]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream overlap requires a GPU")
@pytest.mark.parametrize("dtype", ["fp32", "fp16"])
def test_cuda_overlap_matches_serial(corpus, dtype):
    queries = torch.ones((2, 1), dtype=torch.float32)
    dates = ["2026-01-01", None]
    options = {"k": 2, "block_size": 2, "dtype": dtype, "device": "cuda", "profile_cuda": True}
    serial = corpus.search(queries, dates, **options)
    overlap = corpus.search(queries, dates, overlap=True, **options)
    assert overlap.candidates == serial.candidates
    assert set(overlap.cuda_ms) == {"transfer", "compute", "merge"}


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA requires a GPU"))]


@pytest.mark.parametrize("device", DEVICES)
def test_two_stage_recovers_fp16_rounding_flip(corpus, device):
    queries = torch.ones((2, 1))
    dates = ["2026-01-01", "2025-12-31"]
    options = dict(k=2, block_size=2, dtype="fp16", device=device, profile_cuda=device == "cuda")
    approximate = corpus.search(queries, dates, **options)
    reranked = corpus.search(queries, dates, rerank_pool=5, **options)
    expected_scores = queries[0].double() @ corpus.vectors[:5].double().T
    expected_rows = expected_scores.argsort(descending=True, stable=True)[:2].tolist()
    assert [p["id"] for p in approximate.candidates[0]] == ["a", "b"]
    assert [p["id"] for p in reranked.candidates[0]] == [corpus.passages[r]["id"] for r in expected_rows]
    assert [p["score"] for p in reranked.candidates[0]] == expected_scores[expected_rows].tolist()
    assert reranked.candidates[1] == []
    if device == "cuda":
        assert reranked.cuda_ms["rerank"] > 0


@pytest.mark.parametrize(("dtype", "pool"), [("fp32", 5), ("fp16", 1), ("fp16", 0)])
def test_rerank_requires_fp16_and_enough_candidates(corpus, dtype, pool):
    with pytest.raises(ValueError, match="rerank_pool requires fp16"):
        corpus.search(torch.ones((1, 1)), [None], k=2, device="cpu", dtype=dtype, rerank_pool=pool)


@pytest.mark.parametrize("device", DEVICES)
def test_date_blocks_prune_preserving_id_ties(device):
    passages = [{"id": key, "snapshot_date": day} for key, day in [
        ("z", "2026-01-01"), ("y", "2026-01-02"), ("x", "2026-01-03"),
        ("b", "2026-02-01"), ("c", "2026-02-02"), ("a", "2026-02-03"),
        ("d", "2026-03-01"), ("e", "2026-03-02"), ("f", "2026-03-03"),
        ("g", "2026-04-01")]]
    vectors = torch.ones((len(passages), 1))
    index = ExactIndex(vectors, passages, sort_by="date")
    by_id = ExactIndex(vectors, passages)
    queries = torch.ones((2, 1))
    options = dict(k=2, block_size=3, device=device, overlap=device == "cuda")
    for dates, counters in [
        (["2026-02-03", "2026-01-02"], (4, 2, 4)),
        (["2025-12-31", "2025-12-20"], (4, 4, 10)),
        (["2026-02-03", None], (4, 0, 0)),
    ]:
        result = index.search(queries, dates, **options)
        assert (result.blocks_total, result.blocks_skipped, result.rows_skipped) == counters
        assert result.candidates == by_id.search(queries, dates, **options).candidates
    assert [p["id"] for p in index.search(queries, ["2026-02-03", None], **options).candidates[0]] == ["a", "b"]


@pytest.mark.parametrize("snapshot", [{}, {"snapshot_date": None}, {"snapshot_date": "not-a-date"}])
def test_date_layout_requires_valid_snapshots(snapshot):
    with pytest.raises(ValueError):
        ExactIndex(torch.ones((1, 1)), [{"id": "undated", **snapshot}], sort_by="date")


def test_cpu_never_allocates_staging(corpus):
    corpus.clear_buffers()
    result = corpus.search(torch.ones((1, 1)), [None], device="cpu")
    assert len(result.candidates[0]) == 5
    assert not corpus._buffers
    corpus.clear_buffers()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Pinned staging requires CUDA")
def test_cuda_staging_reuse_and_clear(corpus):
    fresh = ExactIndex(corpus.vectors, corpus.passages, reuse_buffers=False)
    queries = torch.ones((1, 1))
    options = dict(k=2, block_size=2, overlap=True)
    first = corpus.search(queries, [None], **options)
    key = (2, torch.float32, torch.device("cuda", torch.cuda.current_device()))
    staging = corpus._buffers[key]
    assert len(staging[0]) == len(staging[1]) == 2
    assert all(data.is_pinned() and dates.is_pinned() for data, dates in staging[0])
    assert all(data.is_cuda and dates.is_cuda for data, dates in staging[1])
    assert first.candidates == corpus.search(queries, [None], **options).candidates
    assert corpus._buffers[key] is staging
    assert first.candidates == fresh.search(queries, [None], **options).candidates
    assert not fresh._buffers
    corpus.search(queries, [None], dtype="fp16", **options)
    corpus.search(queries, [None], **(options | {"block_size": 3}))
    assert len(corpus._buffers) == 3
    corpus.clear_buffers()
    corpus.clear_buffers()
    assert not corpus._buffers
    assert first.candidates == corpus.search(queries, [None], **options).candidates
    assert corpus._buffers[key] is not staging
