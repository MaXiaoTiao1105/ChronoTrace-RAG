import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed in this CPU-only environment")
class UnversionedRetrievalTest(unittest.TestCase):
    def test_no_date_filter_and_deterministic_ties(self):
        from rag_diag.retrieval.exact import ExactIndex
        passages = [{"id":"b","text":"B"},{"id":"a","text":"A"}]
        vectors = torch.tensor([[1.,0.],[1.,0.]])
        index = ExactIndex(vectors,passages)
        result = index.search(torch.tensor([[1.,0.]]),[None],2,device="cpu")
        self.assertEqual([p["id"] for p in result.candidates[0]],["a","b"])
        with self.assertRaises(ValueError):
            index.search(torch.tensor([[1.,0.]]),["2024-01-01"],2,device="cpu")

    def test_existing_version_filter_is_preserved(self):
        from rag_diag.retrieval.exact import ExactIndex
        passages = [{"id":"a","text":"A","snapshot_date":"2024-01-01"},
                    {"id":"b","text":"B","snapshot_date":"2024-02-01"}]
        index = ExactIndex(torch.tensor([[1.,0.],[1.,0.]]),passages)
        result = index.search(torch.tensor([[1.,0.]]),["2024-01-15"],2,device="cpu")
        self.assertEqual([p["id"] for p in result.candidates[0]],["a"])


if __name__ == "__main__":
    unittest.main()
