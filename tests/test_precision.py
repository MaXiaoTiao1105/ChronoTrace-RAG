import tempfile
import unittest
from pathlib import Path

from rag_diag.diagnosis.fact_graph import build_fact_graph, validate_answer_graph
from rag_diag.repair.controller import RepairController
from rag_diag.storage.database import Store


class PrecisionTest(unittest.TestCase):
    def setUp(self):
        self.q = {"text": "How many interns have worked here?", "doc_id": "x", "as_of": "2024-09-01"}
        self.p = {"id": "x@2024-09-01", "doc_id": "x", "snapshot_date": "2024-09-01",
                  "text": "Since its founding in 2004, about 85 interns have worked here."}
        self.g = build_fact_graph(self.q, self.p)

    def test_scoped_quantity_retains_qualifier_and_source_offsets(self):
        self.assertEqual(self.g["values"], ["85"])
        self.assertEqual(self.g["qualifier"], "about")
        span = self.g["answer_span"]
        self.assertEqual(self.p["text"][span["start"]:span["end"]], "about 85 interns")
        self.assertEqual(validate_answer_graph(self.q, self.g, "about 85 interns [2024-09-01]")["status"], "pass")
        for bad in ["80 interns", "85 interns", "about 85 million interns", "about -85 interns", "about 85 and 2004 interns"]:
            self.assertNotEqual(validate_answer_graph(self.q, self.g, bad + " [2024-09-01]")["status"], "pass", bad)

    def test_citation_repair_does_not_retrieve_or_generate(self):
        def forbidden(*args):
            self.fail("citation repair called retrieval/generation")
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d) / "trace.sqlite3")
            result = RepairController(store, forbidden, forbidden).run({
                "question": self.q, "expected_fact_graph": self.g,
                "context": [self.p], "answer": "about 85 interns [wrong]"})
            self.assertEqual(result["final_status"], "pass")
            self.assertEqual(result["attempts"][0]["repair_action"], "repair_citation")
            self.assertEqual(result["attempts"][0]["generation_time"], 0)
            self.assertEqual(result["unknown_citations"], [])
            self.assertEqual(result["cited_passage_ids"], [self.p["id"]])
            self.assertEqual(len(store.records(kind="repair_acceptance")), 1)
            store.close()

    def test_missing_or_changed_evidence_never_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            store = Store(Path(d) / "trace.sqlite3")
            result = RepairController(store, lambda *a: self.fail("no evidence")).run({
                "question": self.q, "expected_fact_graph": self.g,
                "context": [dict(self.p, text="80 interns")], "answer": "about 85 interns"})
            self.assertEqual(result["final_status"], "review")
            store.close()

    def test_ambiguous_quantity_keeps_full_graph(self):
        graph = build_fact_graph(self.q, dict(self.p, text="85 interns joined and 40 interns left."))
        self.assertNotIn("answer_span", graph)

    def test_empty_answer_and_scale_conflict_never_pass(self):
        graph = build_fact_graph(self.q, dict(self.p, text="8.31 million interns joined."))
        self.assertNotEqual(validate_answer_graph(self.q, graph, "8.31 interns [2024-09-01]")["status"], "pass")
        self.assertNotEqual(validate_answer_graph(self.q, graph, "[2024-09-01]")["status"], "pass")

    def test_model_prefix_is_not_a_counted_object(self):
        question = dict(self.q, text="How many Bv 206S units are in service with Sweden?")
        graph = build_fact_graph(question, dict(self.p, text="Germany (379 Bv 206D/S), Italy (158 units), Sweden (93 units)."))
        self.assertEqual(graph["answer_span"]["text"], "93 units")
        self.assertNotEqual(validate_answer_graph(question, graph, "379 Bv [2024-09-01]")["status"], "pass")

    def test_counted_noun_phrase_is_preserved(self):
        question = dict(self.q, text="How many cloud data centers does Acronis have?")
        graph = build_fact_graph(question, dict(self.p, text="Acronis has 55 cloud data centers worldwide."))
        self.assertEqual(graph["answer_text"], "55 cloud data centers")
