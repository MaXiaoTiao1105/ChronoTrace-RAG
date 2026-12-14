"""Conservative typed projections with exact offsets into supplied evidence.

These rules use question fields and source syntax, never reference answers or IDs.
Ambiguous selections return None rather than choosing a convenient numeric value.
"""
from __future__ import annotations
import re
from decimal import Decimal

NUMBER = r'[+-]?\d+(?:,\d{3})*(?:\.\d+)?'
SCOPE = r'(?:(?:at least|at most|more than|less than|over|under|between|about|around|approximately)\s+)?'
DURATION = NUMBER + r'\s+(?:hours?|minutes?|mins?|seconds?|days?|years?)(?:\s+' + NUMBER + r'\s+(?:minutes?|mins?|seconds?))?'


def field_span(question: str, text: str) -> dict | None:
    q = question.casefold()

    def unique(matches, rule, group=0):
        matches = list(matches)
        if len(matches) != 1:
            return None
        m = matches[0]
        return {'text': m[group], 'start': m.start(group), 'end': m.end(group), 'rule': rule}

    if re.search(r'\b(?:percentage|percent|approval rating)\b', q):
        values = list(re.finditer(SCOPE + NUMBER + r'\s*%', text, re.I))
        # A requested boundary is a scalar; an unqualified range remains ambiguous.
        if len(values) == 2 and re.search(r'\bbetween\s+' + NUMBER + r'\s*%\s+and\s+' + NUMBER + r'\s*%', text, re.I):
            lower = bool(re.search(r'\b(?:lower|minimum)\b', q))
            upper = bool(re.search(r'\b(?:upper|maximum)\b', q))
            if lower != upper:
                ordered = sorted(values, key=lambda m: Decimal(re.search(NUMBER, m[0])[0].replace(',', '')))
                m = ordered[0 if lower else 1]
                bare = re.search(NUMBER + r'\s*%', m[0])
                start = m.start() + bare.start()
                return {'text': bare[0], 'start': start, 'end': start + len(bare[0]), 'rule': 'requested_range_boundary'}
        return unique(values, 'percentage')

    if re.search(r'\b(?:dollars?|usd|fee|cost|price)\b', q):
        money = r'(?P<amount>(?<![A-Za-z])(?:US\$|[$£€₹])\s*' + NUMBER + r'(?:\s+(?:million|billion|thousand))?)'
        matches = list(re.finditer(money, text, re.I))
        if re.search(r'\b(?:us dollar|u\.s\. dollar|usd)\b', q):
            matches = [m for m in matches if m['amount'].startswith(('US$', '$'))]
        return unique(matches, 'requested_currency', 'amount')

    if re.search(r'\b(?:when|year)\b', q):
        if re.search(r'\buntil\b', q):
            return unique(re.finditer(r'\bfrom\s+\d{4}\s+(?:to|through)\s+(?P<year>\d{4})\b', text, re.I), 'interval_end', 'year')
        if re.search(r'\b(?:begin|began|start|started)\b', q):
            return unique(re.finditer(r'\b(?:began|started|begins|starts)\s+(?:in\s+)?(?P<year>\d{4})\b', text, re.I), 'event_start', 'year')
        # Bind a year to the exact quoted entity in the question, within its own clause.
        quoted = re.findall(r'["“]([^"”]+)["”]', question)
        chosen = []
        for name in quoted:
            for m in re.finditer(re.escape(name), text, re.I):
                prefix = text[max(0, m.start()-65):m.start()]
                prefix = re.split(r'\band\b|[;,]', prefix, flags=re.I)[-1]
                years = list(re.finditer(r'\b\d{4}\b', prefix))
                if len(years) == 1:
                    start = m.start() - len(prefix) + years[0].start()
                    chosen.append({'text': years[0][0], 'start': start, 'end': start+4, 'rule': 'quoted_entity_year', 'anchor': name})
        if len(chosen) == 1:
            return chosen[0]

    if re.search(r'\b(?:how long|increments?)\b', q):
        durations = list(re.finditer(DURATION, text, re.I))
        if re.search(r'\bincrements?\b', q):
            return unique(re.finditer(r'\bincrements?\s+(?:of\s+)?(?P<duration>' + DURATION + r')', text, re.I), 'time_increment', 'duration')
        if len(durations) == 1:
            return unique(durations, 'duration')
        selected = []
        identifiers = set(re.findall(r'\b\d{4,}\b', q))
        for m in durations:
            suffix = re.split(r'\band\b|[;]', text[m.end():m.end()+65], flags=re.I)[0]
            if identifiers & set(re.findall(r'\b\d{4,}\b', suffix)):
                selected.append(m)
        return unique(selected, 'duration_for_identifier')

    # Count nouns supplied by the question, not capitalized/model prefixes such as Bv.
    count = re.search(r'\b(?:how many|number of)\s+([a-z][a-z-]*)\b', q)
    if count and (count[1].endswith('s') or count[1] in {'people', 'women', 'men', 'children'}):
        return unique(re.finditer(SCOPE + NUMBER + r'(?:\s*(?:[-–—]|to|and)\s*' + NUMBER + r')?(?:\s+(?:million|billion|thousand))?\s+' + re.escape(count[1]) + r'\b', text, re.I), 'counted_noun')
    return None


def currency_codes(text: str) -> set[str]:
    codes = set()
    for pattern, code in [(r"US\$|\bUSD\b|\bUS dollars?\b|(?<![A-Za-z])\$", "USD"),
                          (r"CAD\$|C\$|\bCAD\b", "CAD"),
                          (r"AUD\$|A\$|\bAUD\b", "AUD"),
                          (r"₹|\bINR\b|\brupees?\b", "INR"),
                          (r"£|\bGBP\b|\bpounds?\b", "GBP"),
                          (r"€|\bEUR\b|\beuros?\b", "EUR")]:
        if re.search(pattern, text, re.I): codes.add(code)
    return codes
