import unittest
from rag_diag.diagnosis.fact_graph import build_fact_graph, validate_answer_graph
from rag_diag.diagnosis.fields import field_span


class TypedFieldTest(unittest.TestCase):
    def check(self, question, text, good, bad):
        q={'text':question};p={'id':'manual@2025-01-01','doc_id':'manual','snapshot_date':'2025-01-01','text':text}
        g=build_fact_graph(q,p)
        self.assertIn('answer_span',g)
        span=g['answer_span'];self.assertEqual(text[span['start']:span['end']],span['text'])
        self.assertEqual(validate_answer_graph(q,g,good,require_citation=False)['status'],'pass')
        for answer in bad:self.assertNotEqual(validate_answer_graph(q,g,answer,require_citation=False)['status'],'pass',answer)

    def test_percentage_not_count_or_score(self):
        self.check('What percentage of reviewers approved?', 'Based on 70 reviews since 2001, 82% approved, with an average score of 7.8/10.', '82%', ['70','7.8/10','83%'])
        self.assertIsNone(field_span('What percentage approved?', '80% approved one option and 20% another.'))

    def test_currency_selects_requested_denomination(self):
        self.check('What is the US dollar equivalent?', 'For 2023-24 the amount is ₹12.5 crore (US$150 million).', 'US$150 million', ['₹12.5','₹150 million','CAD$150 million','US$150 billion','US$151 million'])

    def test_time_endpoint_and_event(self):
        self.check('Until what year was the office operating?', 'The office operated from 1998 to 2018.', '2018', ['1998','2019'])
        self.check('When did the streak begin?', 'A win in 2010 ended a streak that began in 1991.', '1991', ['2010','1992'])

    def test_quoted_entity_year(self):
        self.check('In what year was "Example Film" released?', 'It appeared in the 1994 film "Example Film" and the 1999 film "Another Film".', '1994', ['1999','1995'])

    def test_duration_identifier(self):
        self.check('How long does service 12345 take?', 'It takes 2 hours 30 mins as 12345 Express (60 km/h) and 3 hours 10 mins as 54321 Express (50 km/h).', '2 hours 30 mins', ['3 hours 10 mins','60'])
        self.assertIsNone(field_span('How long does it take?', 'It takes 2 hours or 3 hours depending on service.'))

    def test_question_noun_with_qualifier(self):
        self.check('What is the average number of blinks per minute?', 'The interval is 2–8 seconds, averaging around 18 blinks per minute.', 'around 18', ['18','2–8','around 19'])
        self.check('How many residents live here?', 'As of 2020, approximately 12,500 residents live here.', 'approximately 12,500', ['12,500','approximately 2020'])

    def test_requested_boundary(self):
        self.check('What is the lower percentage estimate?', 'The estimate is between 3.5% and 6.2%.', '3.5%', ['6.2%'])
        self.check('What is the upper percentage estimate?', 'The estimate is between 3.5% and 6.2%.', '6.2%', ['3.5%'])

    def test_reversed_range_still_selects_numeric_lower_bound(self):
        self.check('What is the lower percentage?', 'Estimates vary between 6.2% and 3.5%.', '3.5%', ['6.2%'])
        self.assertIsNone(field_span('What is the lower percentage?', 'Between groups, 3.5% approve and a separate 6.2% abstain.'))

    def test_time_increment_preserves_units(self):
        self.check('What is the maximum increment in minutes?', 'There are 300 minutes available, used in increments of 12 minutes or less.', '12 minutes', ['300 minutes','12','12 hours'])
