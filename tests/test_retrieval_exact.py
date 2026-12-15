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
