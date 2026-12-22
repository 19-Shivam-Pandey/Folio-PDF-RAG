"""Deterministic question normalization and checks on optional model suggestions."""
import re

from .context_validator import STOP, terms
from .intent_classifier import POLITE

# Protect polarity, quantities, units, dates and comparison words. Also retain
# identifiers, acronyms and likely proper names from the original question.
PROTECTED = re.compile(
    r"[$%\u00a3\u20ac\u20b9]|\b[\w.-]*\d[\w./:-]*\b|"
    r"\b(?:not|no|never|except|unless|without|only|non[- ]?\w+|before|after|"
    r"above|below|under|over|less|more|least|most|minimum|maximum|all|"
    r"functional|mandatory|optional|required|prohibited|domestic|international|"
    r"daily|nightly|weekly|monthly|annual|per|days?|hours?|weeks?|months?|years?|"
    r"usd|eur|gbp|inr|kg|km|cm|miles?|percent|dollars?|jan(?:uary)?|feb(?:ruary)?|"
    r"mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?|\w+n['\u2019]t)\b", re.I)


def definitions(question, pages):
    """Expand only an unambiguous long form printed in the scoped documents."""
    names = set(re.findall(r"\b[A-Z]{2,8}\b", question))
    candidates = {}
    if names:
        for page in pages:
            for row in page:
                for m in re.finditer(r"\(([A-Z]{2,8})\)", row["body"]):
                    key = m[1]
                    if key not in names:
                        continue
                    words = re.findall(r"[a-zA-Z]+", row["body"][max(0,m.start()-110):m.start()])[-len(key):]
                    if "".join(w[0].upper() for w in words) == key:
                        candidates.setdefault(key, set()).add(" ".join(words))
    return {k: next(iter(v)) for k, v in candidates.items() if len(v) == 1}


def expand_glossary(normalized, glossary):
    for short, long in glossary.items():
        normalized = re.sub(rf"\b{short}\b", long, normalized)
    return normalized


def protected(question):
    literals = [m[0].casefold() for m in PROTECTED.finditer(question)]
    names = re.findall(r"\b[A-Z]{2,}\b|(?<!^)\b[A-Z][a-z]+\b", question)
    return tuple(literals + [s for s in names if s.casefold() not in literals])


def safe_variant(text, question):
    """Only allow bounded questions with matching literal constraints and a shared subject."""
    if not isinstance(text, str) or not text.isprintable() or not 1 <= len(text) <= 300:
        return False
    if "<|" in text or re.search(r"[;{}]|https?://", text, re.I):
        return False
    if protected(text) != protected(question):
        return False
    if not (text.endswith("?") or re.match(r"^(list|show|tell|find|give|explain)\b", text, re.I)):
        return False
    generic = {"limit", "fee", "cost", "price", "period", "amount", "rate", "policy",
               "maximum", "minimum", "all", "list", "show", "time"}
    shared = (terms(question) & terms(text)) - generic
    return bool(shared) and len(terms(text) - terms(question)) <= 5


def normalize_question(question, pages, tokenizer=None):
    """Remove conversational framing and repair conservative, unambiguous typos."""
    from collections import Counter
    from rapidfuzz import process
    from rapidfuzz.distance import DamerauLevenshtein

    text = " ".join(question.split())
    text = POLITE.sub("", text) or text
    text = re.sub(r"^what['\u2019]s\b", "What is", text, flags=re.I)
    text = re.sub(r"^(?:i (?:want|need) to know|i['\u2019]d like to know|do you know|"
                  r"tell me|help me understand)\s+(?=(?:what|when|where|why|who|which|how)\b)",
                  "", text, flags=re.I)
    text = re.sub(r"^how much time\b", "How long", text, flags=re.I)
    text = re.sub(r"^where (?:do|can|should) (?:i|we) pick up\b", "Where can I collect", text, flags=re.I)
    # Canonicalize only framing. Preserve the subject and every qualifier.
    definition = re.fullmatch(
        r"(?:(?:please|can you|could you)\s+)?(?:define\s+|what (?:is|are) (?:the )?"
        r"(?:meaning|definition) of\s+|give (?:me )?(?:a |the )?definition of\s+)"
        r"(.+?)[?.!]*", text, re.I)
    meaning = re.fullmatch(r"what (?:does|do)\s+(.+?)\s+mean[?.!]*", text, re.I)
    if definition or meaning:
        text = "What is " + (definition or meaning)[1] + "?"
    text = re.sub(r"^(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?"
                  r"(?:list|enumerate|show|give|explain|describe|tell|provide|summarize|outline|share)"
                  r"(?:\s+(?:me|us))?(?:\s+about)?\s+", "", text, flags=re.I)
    if re.match(r"^(?:list|enumerate|show|give|tell|provide|outline|share)\b", POLITE.sub("", question), re.I):
        text = re.sub(r"^(?:all|ll)\s+(?:of\s+)?", "", text, flags=re.I)
    vocab = {word for page in pages for row in page
             for word in re.findall(r"[a-z]+", row["body"].lower()) if len(word) >= 5}
    fixes = {}
    for token in re.findall(r"\b[a-z]{5,32}\b", text):
        if PROTECTED.fullmatch(token):
            continue
        if tokenizer is not None and tokenizer.token_to_id(token) is not None:
            continue
        if token in vocab or token in fixes or token in STOP or len(fixes) >= 16:
            continue
        # Keep short words, identifiers, units and quantities unchanged. A longer
        # word can tolerate two edits, including adjacent transpositions.
        limit = 2 if len(token) >= 10 else 1
        matches = process.extract(token, vocab, scorer=DamerauLevenshtein.distance,
                                  limit=2, score_cutoff=limit)
        fixes[token] = token
        if matches and (len(matches) == 1 or matches[0][1] < matches[1][1]):
            candidate = matches[0][0]
            # Allow any single edit (transposition, substitution, one missing
            # or extra letter: kiled -> killed). A different real word can sit
            # one substitution away (costing vs coating); the strict distance
            # tie-break above must reject that ambiguity.
            missing = sum((Counter(candidate) - Counter(token)).values())
            extra = sum((Counter(token) - Counter(candidate)).values())
            safe_edit = (missing + extra <= 1 or (missing == 1 and extra == 1) or
                         missing == extra == 0)
            if (safe_edit and candidate.startswith("non") == token.startswith("non")
                    and candidate[0] == token[0]
                    and terms(candidate) != terms(token)
                    and candidate.rstrip("s") != token.rstrip("s")):
                fixes[token] = candidate
    cleaned = re.sub(r"\b[a-zA-Z]+\b", lambda m: fixes.get(m[0].lower(), m[0]), text)
    return cleaned or question
