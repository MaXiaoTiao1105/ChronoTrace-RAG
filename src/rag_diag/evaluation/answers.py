"""Conservative answer matching for short snapshot QA references."""

import re
import unicodedata

from rag_diag.diagnosis.root_cause import SNAPSHOT_LABEL


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=\d)|(?<=\d)\s+(?=[\u3400-\u9fff])", "", text)
    return " ".join(text.replace("–", "-").replace("—", "-").strip().rstrip(".。").split())


def score_answer(question: str, answer: str, reference: str) -> str:
    """Return the matching rule, or 'review' when equivalence is unproven."""
    body = normalize(SNAPSHOT_LABEL.sub(" ", re.sub(r"\[(?:[\w.-]+@\d{4}-\d{2}-\d{2}|S\d+)\]", " ", answer)))
    ref = normalize(reference)
    q = normalize(question).rstrip("?？")
    if not ref or not body:
        return "review"
    if body == ref:
        return "exact"
    # Add a unit only when the question names that unit and the gold is bare.
    forms = {ref}
    if re.fullmatch(r"\d+(?:\.\d+)?", ref):
        unit = re.match(r"how many (pages|teams|goals|critics|books|operas|units|states|days|years)\b", q)
        if unit:
            forms.add(f"{ref} {unit[1]}")
    if body in forms:
        return "question_unit"

    # Match complete declarative frames derived from the question. Extra
    # entities, qualifiers, denial and extra values remain available for review.
    frames = []
    for pattern in [
        r"(?:on )?(?:what|which) floor (?:is|was) (.+?)(?: located(?: (?:on|at))?(?: in .+)?)?",
        r"where (?:is|was) (.+?)(?: located)?",
    ]:
        subject = re.fullmatch(pattern, q)
        if subject and re.fullmatch(r"\d+(?:st|nd|rd|th) floor", ref):
            name = re.escape(subject[1])
            frames.append(rf"{name} (?:is|was) (?:located )?(?:at|on) (?:the )?")
    subject = re.fullmatch(r"(.+?)(?:位于|在)(?:几|哪一?)楼", q)
    if subject and re.fullmatch(r"\d+\s*楼", ref):
        frames.append(re.escape(subject[1]) + r"(?:位于|在)")
    predicate = re.fullmatch(r"(?:what|which) (.+?) (is|are|was|were) (.+)", q)
    if predicate:
        frames.append(re.escape(f"{predicate[3]} {predicate[2]} "))
    for form in forms:
        if any(re.fullmatch(frame + re.escape(form), body) for frame in frames):
            return "question_frame"
    return "review"
