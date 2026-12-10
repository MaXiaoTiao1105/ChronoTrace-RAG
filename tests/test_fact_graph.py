import unittest

from rag_diag.diagnosis.fact_graph import build_fact_graph, validate_answer_graph


class FactGraphTest(unittest.TestCase):
    def setUp(self):
        self.question = {"text": "How many teams are there?"}
        self.passage = {
            "id": "league@2024-09-01", "doc_id": "league",
            "snapshot_date": "2024-09-01",
            "text": "There are between 10 and 12 teams.",
        }
        self.expected = build_fact_graph(self.question, self.passage)

    def test_range_and_date_citation_pass(self):
        result = validate_answer_graph(
            self.question, self.expected,
            "There are between 10 and 12 teams. [2024-09-01]", [])
        self.assertEqual(result["status"], "pass")

    def test_missing_range_qualifier_fails(self):
        result = validate_answer_graph(
            self.question, self.expected,
            "There are 10 teams. [league@2024-09-01]", [])
        self.assertEqual(result["status"], "fail")
        self.assertIn("value_mismatch", result["reasons"])

    def test_at_least_and_more_than_are_preserved(self):
        for qualifier in ("at least", "more than"):
            passage = dict(self.passage, text=f"There are {qualifier} 12 teams.")
            expected = build_fact_graph(self.question, passage)
            result = validate_answer_graph(
                self.question, expected,
                f"There are {qualifier} 12 teams. [2024-09-01]", [])
            self.assertEqual(result["status"], "pass", qualifier)

    def test_entity_and_doc_date_citation_pass(self):
        question = {"text": "Where is Canada located?"}
        passage = {
            "id": "geo@2024-09-01", "doc_id": "geo",
            "snapshot_date": "2024-09-01",
            "text": "Canada is located in North America.",
        }
        result = validate_answer_graph(
            question, build_fact_graph(question, passage),
            "canada is in north america [geo@2024-09-01]", [])
        self.assertEqual(result["status"], "pass")

    def test_unverifiable_answer_is_review(self):
        result = validate_answer_graph(self.question, self.expected, "Unknown", [])
        self.assertEqual(result["status"], "review")

    def test_wrong_citation_keeps_factual_answer_in_review(self):
        result = validate_answer_graph(
            self.question, self.expected,
            "Between 10 and 12 teams. [other@2024-09-01]", [])
        self.assertEqual(result["status"], "review")
        self.assertIn("unsupported_citation", result["reasons"])


if __name__ == "__main__":
    unittest.main()
