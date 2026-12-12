import unittest

from rag_diag.diagnosis.fact_graph import build_fact_graph
from rag_diag.repair.controller import RepairController, plan_repair
from rag_diag.repair.prompt import build_repair_prompt


class MemoryStore:
    def __init__(self):
        self.records = []

    def put(self, identifier, kind, payload, parent_id=None):
        self.records.append((identifier, kind, payload, parent_id))


class RepairControllerTest(unittest.TestCase):
    def setUp(self):
        self.question = {"id": "q1", "text": "How many teams are there?", "as_of": "2024-09-01"}
        self.passage = {"id": "league@2024-09-01", "doc_id": "league",
                        "snapshot_date": "2024-09-01", "text": "There are between 10 and 12 teams."}
        self.expected = build_fact_graph(self.question, self.passage)

    def test_plans_minimal_actions(self):
        self.assertEqual(plan_repair("stale_index")["action"], "switch_to_new_index")
        self.assertEqual(plan_repair("context_omission")["action"], "restore_expected_context")
        self.assertEqual(plan_repair("generation_conflict")["action"], "regenerate_answer")
        self.assertEqual(plan_repair("citation_only")["action"], "repair_citation")
        self.assertFalse(plan_repair("insufficient_evidence")["retryable"])

    def test_directed_prompt_keeps_open_graph_and_formats(self):
        prompt = build_repair_prompt(
            self.question, self.expected, ["qualifier_mismatch"],
            ["[2024-09-01]", "[league@2024-09-01]", "[full passage ID]"], [self.passage])
        joined = "\n".join(message["content"] for message in prompt)
        self.assertIn("expected_fact_graph", joined)
        self.assertIn("qualifier_mismatch", joined)
        self.assertIn("scope word", joined)
        self.assertIn("league@2024-09-01", joined)

    def test_fail_retries_then_acceptance_is_traceable(self):
        store = MemoryStore()
        outputs = iter(["There are 10 teams. [league@2024-09-01]",
                        "There are between 10 and 12 teams. [2024-09-01]"])

        def generate(question, context, prompt, mode):
            return {"answer": next(outputs), "cited_passage_ids": []}

        def apply(plan, request):
            self.assertEqual(plan["action"], "regenerate_answer")
            return {"context": [self.passage], "candidates": [self.passage]}

        result = RepairController(store, generate, apply).run({
            "run_id": "run-1", "question": self.question, "expected_fact_graph": self.expected,
            "answer": "There are 10 teams. [league@2024-09-01]",
            "context": [self.passage], "candidates": [self.passage],
            "diagnosis": {"cause": "generation_conflict", "evidence": {}}})
        self.assertEqual(result["final_status"], "pass")
        self.assertEqual(len(result["attempts"]), 2)
        kinds = [record[1] for record in store.records]
        self.assertIn("repair_plan", kinds)
        self.assertIn("repair_attempt", kinds)
        self.assertIn("repair_acceptance", kinds)

    def test_unresolved_failure_returns_review_after_two_retries(self):
        store = MemoryStore()

        def generate(question, context, prompt, mode):
            return {"answer": "Unknown", "cited_passage_ids": []}

        self.expected.pop("answer_span", None)
        result = RepairController(store, generate, lambda plan, request: {}).run({
            "run_id": "run-2", "question": self.question, "expected_fact_graph": self.expected,
            "answer": "There are 10 teams. [league@2024-09-01]",
            "context": [self.passage], "candidates": [self.passage],
            "diagnosis": {"cause": "generation_conflict"}})
        self.assertEqual(result["final_status"], "review")
        self.assertEqual(len(result["attempts"]), 1)
        self.assertIn("repair_review", [record[1] for record in store.records])


if __name__ == "__main__":
    unittest.main()
