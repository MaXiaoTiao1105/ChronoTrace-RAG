import json
import unittest

from rag_diag.diagnosis.semantic import QuestionAwareVerifier, check_items, scope_constraints, parse_object, copied_statement
from rag_diag.repair.controller import RepairController
from rag_diag.diagnosis.fact_graph import build_fact_graph
from rag_diag.diagnosis.root_cause import diagnose


class Support:
    def __init__(self, score=0.99):
        self.value = score

    def score(self, evidence, claims):
        return [self.value for c in claims]


class Store:
    def put(self, *args):
        pass


class SemanticVerificationTest(unittest.TestCase):
    def test_json_array_normalization_preserves_items(self):
        items = [{"id":0,"covered":True,"claim":"17 authors won"}]
        self.assertEqual(parse_object(json.dumps(items)), {"items":items})
        self.assertEqual(parse_object('["winners"]'), {"requirements":["winners"]})

    def test_exact_support_requires_a_whole_sentence(self):
        self.assertTrue(copied_statement("The service does not operate on Sundays.", "The service does not operate on Sundays."))
        self.assertFalse(copied_statement("The service does not operate on Sundays.", "The service operates on Sundays."))
        self.assertFalse(copied_statement("It is false that the service operates on Sundays.", "The service operates on Sundays."))

    def verifier(self, items, support=0.99, requirements=None):
        replies = iter([{"requirements": requirements or ["number of award winners"]}, {"items": items}])
        def audit(messages, tokens):
            return {"answer": json.dumps(next(replies)), "messages": messages}
        return QuestionAwareVerifier(audit, Support(support))

    def test_conversion_must_not_change_or_drop_numbers(self):
        for claim in ["There were 81 winners", "There were many winners"]:
            with self.assertRaises(ValueError):
                check_items(["winners"], "17", "How many won?", [{"id":0,"covered":True,"claim":claim}])

    def test_conversion_cannot_repair_a_candidate_before_checking_it(self):
        for answer, claim in [("17 hours", "17 minutes"), ("nearly 17", "17"),
                              ("Yes", "The service does not operate"), ("No", "The service operates")]:
            with self.assertRaises(ValueError):
                check_items(["requested fact"], answer, "What is the answer?",
                            [{"id":0,"covered":True,"claim":claim}])

    def test_all_question_requirements_must_be_accounted_for(self):
        with self.assertRaises(ValueError):
            check_items(["members", "branches"], "17", "How many?", [{"id":0,"covered":True,"claim":"17 members"}])

    def test_missing_conjunct_cannot_pass_on_one_supported_claim(self):
        v = self.verifier([{"id":0,"covered":True,"claim":"There are 17 branches"},
                           {"id":1,"covered":False,"claim":""}], requirements=["branches", "members"])
        result = v({"text":"How many branches and members?"}, {"text":"17 branches and 600 members"}, "17 branches")
        self.assertEqual(result["status"], "fail")
        self.assertIn("missing_requested_field", result["reasons"])

    def test_unsupported_relation_cannot_pass_on_matching_number(self):
        v = self.verifier([{"id":0,"covered":True,"claim":"17 authors won the award"}], support=0.01)
        result = v({"text":"How many authors won?"}, {"text":"17 nominated; 8 won."}, "17")
        self.assertEqual(result["status"], "fail")

    def test_fully_supported_complete_answer_passes(self):
        v = self.verifier([{"id":0,"covered":True,"claim":"17 authors won the award"}])
        result = v({"text":"How many authors won?"}, {"text":"17 authors won the award."}, "17")
        self.assertEqual(result["status"], "pass")

    def test_uncertain_or_invalid_score_is_review(self):
        for value in [0.6, float("nan")]:
            v = self.verifier([{"id":0,"covered":True,"claim":"17 authors won"}], support=value)
            self.assertEqual(v({"text":"How many won?"}, {"text":"Of those nominated, 17 won."}, "17")["status"], "review")

    def test_gray_zone_requires_supported_old_claim_and_bound_context(self):
        question = {"text": "Where is the main office?", "doc_id": "office", "as_of": "2024-06-01"}
        old = {"id": "office@2024-01-01", "doc_id": "office", "snapshot_date": "2024-01-01",
               "title": "January", "text": "The headquarters is in Boston."}
        latest = {"id": "office@2024-06-01", "doc_id": "office", "snapshot_date": "2024-06-01",
                  "text": "The headquarters is in Chicago."}
        catalog = [old, latest]
        for new_score, old_score, detected in [(0.25, 0.92, True), (0.25, 0.2, False), (0.47, 0.85, False)]:
            with self.subTest(new_score=new_score, old_score=old_score):
                verifier = self.verifier([{"id": 0, "covered": True, "claim": "The main office is in Boston."}])
                inputs = []
                def score(evidence, claims):
                    inputs.append((evidence, claims))
                    return [new_score if len(inputs) == 1 else old_score]
                verifier.support.score = score
                check = verifier(question, latest, "Boston.", previous_passage=old)
                self.assertEqual(check["status"], "review")
                self.assertEqual(check["previous_passage_id"], old["id"])
                self.assertEqual(check["old_support_input"], "January\n" + old["text"])
                self.assertEqual(check["old_support_scores"], [old_score])
                self.assertEqual(check["contrastive_deltas"], [old_score - new_score])
                self.assertIs(inputs[0][1], inputs[1][1])
                run = {"question": question, "answer": "Boston.", "context": [latest],
                       "candidates": [latest], "index_version": "index", "index_passage_ids": [latest["id"]]}
                result = diagnose(run, catalog, semantic_result=check, contrastive=True)
                self.assertEqual(result["cause"], "generation_conflict" if detected else "no_version_fault_detected")
                self.assertEqual(diagnose(run, catalog, semantic_result=check)["cause"], "no_version_fault_detected")
                if detected:
                    self.assertEqual(result["evidence"][-1]["verification_mode"], "contrastive")
                    for changes, cause in [
                        ({"answer": "No, it is not Boston."}, "no_version_fault_detected"),
                        ({"answer": "I cannot answer."}, "no_version_fault_detected"),
                        ({"context": [{**latest, "text": "changed"}]}, "no_version_fault_detected"),
                        ({"context": []}, "context_omission"),
                        ({"candidates": []}, "retrieval_miss"),
                        ({"index_passage_ids": []}, "stale_index"),
                    ]:
                        self.assertEqual(diagnose({**run, **changes}, catalog, semantic_result=check,
                                                  contrastive=True)["cause"], cause)
                    for stale_check in [{**check, "old_support_input": "changed"}, {**check, "claims": []}]:
                        self.assertEqual(diagnose(run, catalog, semantic_result=stale_check, contrastive=True)["cause"],
                                         "no_version_fault_detected")
                    single = {**check, "support_scores": [0.08], "status": "fail"}
                    self.assertEqual(diagnose(run, catalog, semantic_result=single)["evidence"][-1]["verification_mode"],
                                     "single_side")

    def test_scope_constraints_check_asserted_values_not_target_selection(self):
        self.assertEqual(scope_constraints("Nearly 820 books and 12 shelves.", "820 books", ["820 books"]), ["scope_not_preserved"])
        self.assertEqual(scope_constraints("Nearly 820 books and 12 shelves.", "12 shelves", ["12 shelves"]), [])
        self.assertEqual(scope_constraints("Up to 820 books.", "At most 820 books", ["At most 820 books"]), [])

    def test_graph_mismatch_cannot_overwrite_semantically_supported_answer(self):
        q = {"text":"How many authors won?"}
        p = {"id":"a@2024-01-01", "text":"80 authors were nominated; 17 won."}
        expected = build_fact_graph(q,p)
        expected["values"] = ["80"]
        def no_generation(*args):
            self.fail("A supported answer must not be regenerated")
        controller = RepairController(Store(), no_generation, verifier=lambda *a:{"status":"pass","reasons":[],"retryable":False})
        result = controller.run({"question":q,"answer":"17", "context":[p],"expected_fact_graph":expected,"require_citation":False})
        self.assertEqual(result["final_status"],"pass")
        self.assertEqual(result["answer"],"17")
        self.assertEqual(result["fact_check"]["graph_audit"]["status"],"fail")

    def test_missing_applicable_context_cannot_pass(self):
        q = {"text":"How many won?"}; p = {"id":"a@2024-01-01","text":"17 won."}
        def no_calls(*args):
            self.fail("Absent evidence must not reach a model")
        result = RepairController(Store(), no_calls, verifier=no_calls).run({"question":q,"answer":"17",
            "context":[],"expected_fact_graph":build_fact_graph(q,p),"require_citation":False})
        self.assertEqual(result["final_status"],"review")
        self.assertEqual(result["attempts"],[])


if __name__ == "__main__":
    unittest.main()
