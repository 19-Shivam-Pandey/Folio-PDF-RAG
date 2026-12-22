"""Rule-based English intent detection, independent of weights and providers."""
from contextvars import ContextVar
import re

from .query_decomposer import clauses, comparison

INTENT = ContextVar("query_intent", default="fact")

DOCUMENT_OVERVIEW = re.compile(
    r"what (?:is|are) (?:this|the|my) (?:document|pdf|file|text) about[?!.]*", re.I)
SUMMARY = re.compile(
    r"^(?:summari[sz]e|(?:give (?:me )?|provide )?(?:a |an |the )?(?:brief )?"
    r"(?:summary|overview)(?: of)?|(?:what are the )?key points(?: of| from| in)?)"
    r"(?:\s+|$)", re.I)
POLITE = re.compile(r"^(?:please\s+)?(?:(?:could|can|would)\s+you\s+)?(?:please\s+)?", re.I)


def classify(question):
    text = POLITE.sub("", question.strip()).lower()
    if not text or re.fullmatch(r"(?:help|what can you do|how do i use (?:this|folio))[?!.]*", text):
        return "help"
    if len(clauses(text)) > 1:
        return "compound"
    if comparison(text):
        return "comparison"
    if SUMMARY.match(text) or DOCUMENT_OVERVIEW.fullmatch(text):
        return "summary"
    if re.search(r"\bhow many\b", text):
        return "count"
    if re.search(r"\b(?:how long|how soon|how much time|when|what (?:day|date|time))\b", text):
        return "time"
    if re.search(r"\bhow much\b", text):
        return "amount"
    if re.match(r"(?:list|enumerate|show|outline|give me all|what are (?:all )?the requirements)\b", text):
        return "list_section"
    if re.search(r"\b(?:deadline|due)\b", text):
        return "time"
    if re.match(r"where\b", text):
        return "location"
    if re.match(r"why\b", text):
        return "reason"
    if re.match(r"(?:how (?:to|do|can|should)|steps (?:for|to))\b", text):
        return "procedure"
    if re.search(r"\b(?:limit|fee|price|cost|period|rate|allowance|amount|penalty)s?\b", text):
        return "fact"
    if re.match(r"(?:define|what (?:is|are)|what['\u2019]s|what (?:does|do) .+ mean)\b", text):
        return "definition"
    return "fact"
