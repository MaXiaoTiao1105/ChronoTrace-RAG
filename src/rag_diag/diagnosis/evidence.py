"""Bind a question entity to an explicit, source-offset evidence fragment."""
from __future__ import annotations
import re

# Language aliases only: no question IDs, answer values, or model-subtype equivalence.
ENTITY_ALIASES = {"swedish": "sweden", "german": "germany", "italian": "italy",
                  "french": "france", "spanish": "spain", "greek": "greece",
                  "singaporean": "singapore", "dutch": "netherlands"}
ATTRIBUTED = re.compile(r"(?P<entity>[A-Z][\w’'-]*(?:[ \t]+[A-Z][\w’'-]*){0,5})[ \t]*\((?P<fact>[^()]*)\)")


def attributed_span(question: str, text: str) -> dict | None:
    """Select a unique explicit entity(attribute) by a question mention or alias.

    Numeric/model prefixes never act as entity aliases. Conflicting occurrences
    for the same entity are ambiguous and return None.
    """
    mentions = question.casefold()
    matches = list(ATTRIBUTED.finditer(text))
    selected = []
    for m in matches:
        entity = m["entity"].casefold()
        mention = entity if re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", mentions) else None
        method = "exact"
        if not mention:
            aliases = [a for a, e in ENTITY_ALIASES.items() if e == entity and re.search(r"\b" + a + r"\b", mentions)]
            if len(aliases) == 1:
                mention, method = aliases[0], "language_alias"
        if mention and re.search(r"\d", m["fact"]):
            selected.append((m, mention, method))
    if len(selected) != 1:
        return None
    m, mention, method = selected[0]
    return {"text": m["fact"], "start": m.start("fact"), "end": m.end("fact"),
            "binding": {"entity": m["entity"], "question_mention": mention,
                        "method": method, "alternatives": [x["entity"] for x in matches]}}
