"""Resolve short references using only a previously grounded, scoped subject."""
import re

from .intent_classifier import POLITE
from .query_decomposer import clauses

GREETING = re.compile(
    r"^(?:h+i+|h+e+l+o+|h+e+y+|good\s+(?:morning|afternoon|evening))"
    r"(?:\s+(?:there|folio))?(?=$|[\s!,.?:])[\s!,.?:]*", re.I)
ATTRIBUTE = re.compile(
    r"(?:(?:what|how) about|what (?:is|are)|(?:tell me about|list|explain|describe|show me))"
    r"\s+(?:its|their)\s+([^?!;]{1,90})[?!.]*", re.I)
REFERENCE = re.compile(
    r"\b(?!(?-i:IT)\b)(?:it|they|them|this|that)\b"
    r"(?=[?!.]*$|\s+(?:cost|work|last|do|due|used|cover|apply|include|mean)\b)", re.I)


def resolve_followup(question, subject):
    """Return the standalone wording and whether to retain the previous topic."""
    text = POLITE.sub("", question).rstrip("?!. ")
    if len(clauses(text)) > 1:
        return question, False
    attr = ATTRIBUTE.fullmatch(text)
    if not attr:
        attr = re.fullmatch(
            r"(?:(?:what|how) about|and) (?:the )?"
            r"(advantages|disadvantages|benefits|risks|drawbacks|cost|fees?|deadline|requirements)", text, re.I)
    if attr:
        if not subject:
            return "", True
        verb = "are" if attr[1].lower().endswith("s") else "is"
        return f"What {verb} the {attr[1]} of {subject}?", True
    if re.fullmatch(r"(?:tell me more|explain further|elaborate|go on)(?: about (?:it|that))?", text, re.I):
        return ("Summarize " + subject if subject else ""), True
    if re.match(r"(?:what|when|where|why|how|who|is|are|can|does|do|explain|describe|summari[sz]e)\b", text, re.I):
        if REFERENCE.search(text):
            return (REFERENCE.sub(lambda _: subject, text, count=1) + "?" if subject else ""), True
    return question, False


def grounded_subject(question, sources, intent):
    if len(sources) != 1 or intent in {"compound", "comparison", "summary"}:
        return ""
    text = POLITE.sub("", question).rstrip("?!. ")
    topic = re.fullmatch(
        r"(?:what (?:is|are)|what['\u2019]s|define|explain|describe|tell me about|list)"
        r" (?:the |a |an )?([^?!;]{2,90})", text, re.I)
    if not topic:
        topic = re.fullmatch(r"what (?:does|do) (.{2,90}) mean", text, re.I)
    if topic and not re.search(r"\b(?:and|or|its|their|it|they)\b", topic[1], re.I):
        return topic[1]
    return ""
