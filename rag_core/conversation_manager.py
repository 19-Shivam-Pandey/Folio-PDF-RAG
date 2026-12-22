"""Resolve references against scoped conversation turns before retrieval."""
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
    if re.fullmatch(r"(?:tell me more|explain (?:it |that )?further|elaborate|go on|(?:give me )?more details|what else)(?: about (?:it|that))?", text, re.I):
        return ("Summarize " + subject if subject else ""), True
    if re.match(r"(?:what|when|where|why|how|who|is|are|can|does|do|explain|describe|summari[sz]e)\b", text, re.I):
        if REFERENCE.search(text):
            return (REFERENCE.sub(lambda _: subject, text, count=1) + "?" if subject else ""), True
    return question, False


def grounded_subject(question, sources, intent, mode=""):
    if not sources or intent in {"compound", "comparison"} or mode in {"conflict", "partial"}:
        return ""
    if len({s["document_id"] for s in sources}) != 1:
        return ""
    text = POLITE.sub("", question).rstrip("?!. ")
    topic = re.fullmatch(
        r"(?:what (?:is|are)|what['\u2019]s|define|explain|describe|tell me about|list|show me|summari[sz]e)"
        r" (?:all )?(?:the |a |an )?([^?!;]{2,90})", text, re.I)
    if not topic:
        topic = re.fullmatch(r"what (?:does|do) (.{2,90}) mean", text, re.I)
    if not topic and mode == "section":
        topic = re.fullmatch(r"([^?!;]{2,90})", text)
    if topic and not re.search(r"\b(?:and|or|its|their|it|they)\b", topic[1], re.I):
        return topic[1]
    return ""


def active_turns(history, session):
    """Continue an existing thread first. A new thread starts with recent context."""
    own = [turn for turn in history if turn["conversation_id"] == session]
    if not own:
        return history
    # Carry the context available when this chat began. Later, unrelated chats
    # must not change what a pronoun in a reopened thread refers to.
    oldest = max(i for i, t in enumerate(history) if t["conversation_id"] == session)
    return [*own, *history[oldest+1:]]


def interpret(question, turns):
    """Return standalone question, retained subject and optional local recall."""
    text = POLITE.sub("", question).strip(" .?!").casefold()
    last = next((t for t in turns if t["mode"] not in {"help", "clarify", "memory"}), None)
    subject = last["subject"] if last else ""
    if re.fullmatch(r"what (?:did i (?:just )?ask(?: you)?(?: before| earlier| last)?|"
                    r"was my (?:last|previous) question)", text):
        reply = f'You asked "{last["question"]}"' if last else "I have no earlier question in this scope."
        return question, "", (reply, [])
    if re.fullmatch(r"(?:repeat (?:that|your (?:last|previous) answer)|what (?:did you (?:just )?say|"
                    r"was your (?:last|previous) answer))", text):
        if last:
            return question, "", (last["answer"], last["sources"])
        return question, "", ("I have no earlier answer in this scope.", [])
    if re.fullmatch(r"(?:what (?:have we|did we) (?:discuss|talk about)|"
                    r"summari[sz]e (?:our|this|the) (?:conversation|chat))", text):
        topics = [t["question"] for t in turns if t["mode"] not in {"memory", "help", "clarify"}][:6]
        reply = ("Recent questions\n" + "\n".join("- " + t for t in reversed(topics))
                 if topics else "I have no earlier questions in this scope.")
        return question, "", (reply, [])
    if subject:
        other = re.fullmatch(r"compare (?:it|that|them) (?:with|to) ([^?!;]{1,100})", question.strip(" .?!"), re.I)
        if other:
            return f"Compare {subject} and {other[1]}", "", None
        if re.fullmatch(r"(?:and )?(?:what|how) about (?:the )?(?:non[- ]?)?functional(?: ones)?", text):
            if re.fullmatch(r"(?:non[- ]?)?functional requirements", subject, re.I):
                label = "non-functional" if "non" in text else "functional"
                return f"List the {label} requirements", "", None
    if re.fullmatch(r"compare (?:them|these|both|the two)|what is the difference between them", text):
        subjects = []
        for turn in turns:
            name = turn["subject"]
            if name and name.casefold() not in {s.casefold() for s in subjects}:
                subjects.append(name)
            if len(subjects) == 2:
                return f"Compare {subjects[1]} and {subjects[0]}", "", None
        return "Compare them", "", None
    if last and last["mode"] == "section":
        ordinal = re.fullmatch(r"(?:what (?:is|was)|repeat|show me|read) (?:the )?"
                               r"(first|second|third|fourth|fifth|\d{1,2}(?:st|nd|rd|th)?)"
                               r"(?: one| point| item| requirement)?", text)
        if ordinal:
            names = ["first", "second", "third", "fourth", "fifth"]
            word = ordinal[1]
            number = names.index(word) + 1 if word in names else int(re.match(r"\d+", word)[0])
            items = [line[2:] for line in last["answer"].splitlines() if line.startswith("\u2022 ")]
            if 1 <= number <= len(items):
                return question, "", (items[number-1], last["sources"])
            return question, "", ("That item is outside the previous list.", [])
    resolved, followup = resolve_followup(question, subject)
    return resolved, subject if followup else "", None
