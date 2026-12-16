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

    def test_semantic_citation_repair_reuses_check_and_retains_original(self):
        for original in ["There are between 10 and 12 teams.", "There are between 10 and 12 teams. [2024-09-01]"]:
            with self.subTest(original=original):
                store = MemoryStore()
                checked = []
                def verify(question, passage, answer):
                    checked.append(answer)
                    return {"status": "pass", "reasons": [], "retryable": False}
                def no_generation(*args):
                    self.fail("Citation repair must not generate")
                result = RepairController(store, no_generation, verifier=verify).run({
                    "run_id": "cite", "question": self.question, "expected_fact_graph": self.expected,
                    "answer": original, "context": [self.passage], "candidates": [self.passage],
                    "require_citation": True})
                self.assertEqual(checked, [original])
                self.assertEqual(result["final_status"], "pass")
                self.assertEqual(result["answer"], "There are between 10 and 12 teams. [league@2024-09-01]")
                self.assertEqual(result["cited_passage_ids"], [self.passage["id"]])
                self.assertEqual(result["all_answers"][0]["answer"], original)
                self.assertEqual(store.records[0][2]["candidates"], [self.passage])
                attempt = result["attempts"][0]
                self.assertEqual(attempt["repair_plan"]["cause"], "citation_only")
                self.assertEqual(attempt["generation_time"], 0)
                self.assertTrue(attempt["reused_semantic_verification"])

    def test_contrastive_review_regenerates_then_repairs_citation(self):
        generated = []
        original = "There are many teams."
        def verify(question, passage, answer):
            return ({"status": "review", "reasons": ["claim_not_supported"], "retryable": False}
                    if answer == original else {"status": "pass", "reasons": [], "retryable": False})
        def generate(question, context, prompt, mode):
            generated.append(prompt)
            return {"answer": "There are between 10 and 12 teams."}
        result = RepairController(MemoryStore(), generate, verifier=verify, max_retries=1).run({
            "question": self.question, "expected_fact_graph": self.expected,
            "answer": original, "context": [self.passage], "require_citation": True,
            "diagnosis": {"cause": "generation_conflict", "evidence": [{"verification_mode": "contrastive"}]}})
        self.assertEqual(result["final_status"], "pass")
        self.assertEqual(len(generated), 1)
        self.assertIn("Use the exact citation [league@2024-09-01].", generated[0][0]["content"])
        self.assertEqual([a["repair_action"] for a in result["attempts"]], ["regenerate_answer", "repair_citation"])

    def test_joint_semantic_support_cannot_be_rebound_to_one_passage(self):
        from rag_diag.trace.input import context_bundle

        context = [self.passage, {"id": "rules", "text": "The league has two divisions."}]
        bundle = context_bundle(context)
        expected = {"passage_id": bundle["id"], "evidence_text": bundle["text"],
                    "evidence_passages": bundle["evidence_passages"]}
        def no_generation(*args):
            self.fail("Ambiguous citation must go to review")
        result = RepairController(MemoryStore(), no_generation,
            verifier=lambda *args: {"status": "pass", "reasons": [], "retryable": False}).run({
                "question": self.question, "expected_fact_graph": expected, "answer": "There are 10 to 12 teams.",
                "context": context, "require_citation": True})
        self.assertEqual(result["final_status"], "review")
        self.assertEqual(result["attempts"], [])


if __name__ == "__main__":
    unittest.main()
