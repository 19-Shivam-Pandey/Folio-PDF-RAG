"""Choose an execution path before the first embedding or model call."""
from dataclasses import dataclass
import re

from .config import RagError
from .intent_classifier import DOCUMENT_OVERVIEW, POLITE, SUMMARY, classify
from .query_decomposer import clauses, comparison


@dataclass(frozen=True)
class Route:
    intent: str
    subjects: tuple[str, ...] = ()
    clarification: str = ""


def route(question):
    intent = classify(question)
    text = POLITE.sub("", question)
    if intent == "compound" and len(clauses(question)) > 5:
        raise RagError(422, "invalid_input", "Ask up to five questions at a time.")
    if intent == "comparison":
        return Route(intent, comparison(text))
    if intent == "summary":
        if DOCUMENT_OVERVIEW.fullmatch(text):
            return Route(intent)
        target = SUMMARY.sub("", text, count=1).strip(" .?!")
        if re.fullmatch(r"(?:(?:the|this|my) )?(?:pdf|document|file|text)?", target, re.I):
            return Route(intent)
        return Route(intent, (target,))
    if re.fullmatch(r"(?:compare(?: them| these| both)?|what is the difference)[?!.]*", text, re.I):
        return Route("clarify", clarification="Which two things would you like to compare?")
    return Route(intent)


def section_targets(question, intent):
    """Probe the exact heading first, then a short procedure heading if applicable."""
    from .answers import section_query

    if intent == "compound":
        return
    target = section_query(question)
    if target:
        yield target
    if intent == "procedure":
        action = re.sub(r"^(?:how (?:do|can|should) (?:i|we)|how to|steps to)\s+", "",
                        question, flags=re.I)
        if action != question:
            for phrase in (action, "How to " + action):
                candidate = section_query(phrase)
                if candidate and candidate != target:
                    yield candidate
