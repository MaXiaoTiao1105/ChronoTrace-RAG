import tempfile
import unittest
from pathlib import Path
from rag_diag.diagnosis.fact_graph import build_fact_graph, validate_answer_graph
from rag_diag.repair.controller import RepairController
from rag_diag.storage.database import Store


class EntityBindingTest(unittest.TestCase):
    def setUp(self):
        self.q = {'text': 'How many Bv 206S units are in service with the Swedish armed forces?', 'doc_id': 'vehicles', 'as_of': '2024-09-01'}
        self.p = {'id': 'vehicles@2024-09-01', 'doc_id': 'vehicles', 'snapshot_date': '2024-09-01',
                  'text': 'Germany (379 Bv 206D/S ordered), Italy (158 units), Sweden (93 units), Singapore (300 units).'}
        self.g = build_fact_graph(self.q, self.p)

    def test_country_binding_and_negative_controls(self):
        self.assertEqual(self.g['values'], ['93'])
        self.assertEqual(self.g['binding']['entity'], 'Sweden')
        span = self.g['answer_span']
        self.assertEqual(self.p['text'][span['start']:span['end']], '93 units')
        check = validate_answer_graph(self.q, self.g, '93 units', require_citation=False)
        self.assertEqual(check['status'], 'pass')
        self.assertEqual(check['citation_check']['status'], 'review')
        for bad in ['50 units', '379 units', 'Germany has 93 units', 'The German army has 93 units', 'Sweden has 93 million units', 'Sweden does not have 93 units']:
            self.assertNotEqual(validate_answer_graph(self.q, self.g, bad, require_citation=False)['status'], 'pass', bad)

    def test_missing_unit_fast_path_and_internal_provenance(self):
        def forbidden(*a): self.fail('unit fix must not call retrieval or generation')
        with tempfile.TemporaryDirectory() as d:
            s = Store(Path(d)/'x.sqlite3')
            result = RepairController(s, forbidden, forbidden).run({'question': self.q, 'expected_fact_graph': self.g, 'context': [self.p], 'answer': '93', 'require_citation': False})
            self.assertEqual(result['final_status'], 'pass')
            self.assertEqual(result['answer'], '93 units')
            self.assertEqual(result['attempts'][0]['repair_action'], 'restore_unit')
            self.assertTrue(result['evidence_support']['grounded_in_context'])
            s.close()

    def test_conflicting_same_entity_not_selected(self):
        g = build_fact_graph(self.q, dict(self.p, text='Sweden (93 units), Sweden (94 units).'))
        self.assertNotIn('binding', g)
        self.assertNotEqual(validate_answer_graph(self.q, g, '93 units', require_citation=False)['status'], 'pass')

    def test_entity_age_is_bound_without_other_peoples_ages(self):
        q = dict(self.q, text='How old is Piran Ball?')
        g = build_fact_graph(q, dict(self.p, text='Alex Ball (19*), Lamorna Luckhurst (14*) and Piran Ball (13*)'))
        self.assertEqual(g['values'], ['13'])
        self.assertEqual(g['binding']['entity'], 'Piran Ball')

    def test_unchanged_failure_stops_before_second_model_call(self):
        q = dict(self.q, text='How many items are there?')
        p = dict(self.p, text='The total is 50.')
        g = build_fact_graph(q, p)
        calls = []
        def generate(*args):
            calls.append(1)
            return {'answer': '40'}
        with tempfile.TemporaryDirectory() as d:
            s = Store(Path(d)/'x.sqlite3')
            result = RepairController(s, generate).run({'question':q,'expected_fact_graph':g,'context':[p],'answer':'40','require_citation':False})
            self.assertEqual(result['final_status'], 'review')
            self.assertEqual(len(calls), 1)
            s.close()

    def test_question_numbers_are_context_not_required_answers(self):
        q = dict(self.q, text='In what year did the single reach #21?')
        g = build_fact_graph(q, dict(self.p, text='His 1972 single reached #21 on the chart.'))
        self.assertEqual(g['values'], ['1972'])
        self.assertEqual(validate_answer_graph(q, g, '1972', require_citation=False)['status'], 'pass')
        self.assertNotEqual(validate_answer_graph(q, g, '1974', require_citation=False)['status'], 'pass')

    def test_rank_abbreviation_is_not_negation(self):
        q = dict(self.q, text='How many women ranked No. 1 have been year-end No. 1?')
        g = build_fact_graph(q, dict(self.p, text='Of the women ranked No. 1, 16 have been year-end No. 1.'))
        self.assertEqual(g['values'], ['16'])
        self.assertFalse(g['negated'])
        self.assertEqual(validate_answer_graph(q, g, '16', require_citation=False)['status'], 'pass')

    def test_population_context_year_and_fee_age_group(self):
        q = dict(self.q, text='What is the population of Exampletown?')
        g = build_fact_graph(q, dict(self.p, text='As of 2019, the population of Exampletown was 5,497.'))
        self.assertEqual(g['values'], ['5,497'])
        self.assertEqual(validate_answer_graph(q, g, '5,497', require_citation=False)['status'], 'pass')
        q = dict(self.q, text='What is the annual fee for children aged 4–5 years?')
        g = build_fact_graph(q, dict(self.p, text='The annual fee is £14,280 for children aged 4–5 years.'))
        self.assertEqual(g['values'], ['14,280'])
        self.assertIsNone(g['unit'])
        self.assertEqual(validate_answer_graph(q, g, '£14,280', require_citation=False)['status'], 'pass')
