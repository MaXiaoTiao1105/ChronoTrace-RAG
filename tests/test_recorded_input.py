import copy
import unittest

from rag_diag.trace.input import context_bundle, normalize_record, supporting_context
from rag_diag.trace.recorded import repair_record


class Store:
    def __init__(self, record):
        self.data = {"run":record}

    def get(self, key):
        return self.data[key]

    def put(self, key, kind, payload, parent=None):
        self.data[key] = payload


class RecordedInputTest(unittest.TestCase):
    def setUp(self):
        self.context = [{"id":"north", "title":"North", "text":"Mira was born in Haven."},
                        {"id":"south", "title":"Haven", "text":"Haven is in Westland."}]
        self.record = {"schema_version":"rag-record-v1", "question":{"id":"q", "text":"In which country was Mira born?"},
                       "context":self.context,"candidates":self.context,"answer":"Westland"}

    def test_no_fabricated_dates_or_gold_document_id(self):
        value = normalize_record(self.record)
        self.assertNotIn("as_of",value["question"])
        self.assertNotIn("doc_id",value["question"])
        self.assertNotIn("snapshot_date",context_bundle(self.context))

    def test_labels_must_be_separate(self):
        for field in ["reference", "gold_answer", "supporting_facts"]:
            with self.assertRaises(ValueError):
                normalize_record({**self.record,field:"answer"})

    def test_inconsistent_passage_content_is_rejected(self):
        r = copy.deepcopy(self.record)
        r["candidates"] = [{"id":"north","text":"Different text"}]
        with self.assertRaises(ValueError):
            normalize_record(r)

    def test_all_original_passages_required_for_joint_evidence(self):
        bundle = context_bundle(self.context)
        expected = {"passage_id":bundle["id"],"evidence_text":bundle["text"],"evidence_passages":bundle["evidence_passages"]}
        self.assertEqual(supporting_context(self.context,expected),[bundle])
        self.assertEqual(supporting_context(self.context[:1],expected),[])
        changed = copy.deepcopy(self.context);changed[1]["text"]="Haven is in Eastland."
        self.assertEqual(supporting_context(changed,expected),[])

    def test_joint_context_is_reused_without_catalog_or_answer_labels(self):
        class Generator:
            def verifier(inner, question, evidence, answer):
                self.assertIn("Mira was born",evidence["text"])
                self.assertIn("Haven is in Westland",evidence["text"])
                return {"status":"pass","reasons":[],"retryable":False}

            def generate_messages(inner, *args):
                self.fail("Supported answer must not be regenerated")
        result = repair_record(Store(self.record),"run",Generator())
        self.assertEqual(result["final_status"],"pass")
        self.assertEqual(result["evidence_support"]["passage_ids"],["north","south"])
        self.assertEqual(result["attempts"],[])


if __name__ == "__main__":
    unittest.main()
