"""Conservative query plans. Rewrites suggest searches and never become evidence."""
from contextvars import ContextVar
from dataclasses import dataclass
import logging
import re
from time import perf_counter

from .answers import clauses, terms
from .local_qwen import rewrite

TRACE = ContextVar("query_mode", default="bypass")
log = logging.getLogger(__name__)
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


@dataclass(frozen=True)
class QueryPlan:
    corrected_query: str
    intent: str
    expanded_queries: tuple[str, ...]
    sub_questions: tuple[str, ...]
    protected_terms: tuple[str, ...]
    glossary_query: str = ""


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


def plan(settings, original, normalized, pages):
    """Generate a guarded structured plan or use the conservative local parse."""
    parts = clauses(original)
    split = tuple(parts) if len(parts) > 1 else ()
    intent = ("compound" if split else "list_section" if
              re.match(r"(?i)^(?:please )?(?:list|show|tell|give)\b", original) else "fact")
    base = QueryPlan(normalized, intent, (), split, protected(original))
    path = settings.local_model or (settings.llm if settings.provider == "local" else "")
    if not path or len(original) > 300 or "<|" in original:
        TRACE.set("rules")
        return base
    start = perf_counter()
    glossary = definitions(original, pages)
    try:
        raw = rewrite(path, original, normalized, glossary)
        if not isinstance(raw, list) or len(raw) != 4:
            raise ValueError
        label, corrected, variant, proposed = raw
        if label not in ("fact", "list_section", "compound") or not isinstance(proposed, list):
            raise ValueError
        if (not isinstance(corrected, str) or not isinstance(variant, str)
                or len(proposed) > 5 or any(not isinstance(q, str) for q in proposed)):
            raise ValueError
    except Exception as exc:
        TRACE.set("rules-fallback")
        log.warning("query_planning_failed type=%s", type(exc).__name__)
        return base
    finally:
        log.info("query_plan_ms=%.1f", 1000 * (perf_counter()-start))
    # A model cannot add an intent, new subtopic or unsupported abbreviation.
    # An expanded phrase is allowed only if its initials and long form agree.
    expanded = normalized
    for short, long in glossary.items():
        expanded = re.sub(rf"\b{short}\b", long, expanded)
    variants = []
    if expanded != normalized:
        variants.append(expanded)
    if split:
        # Keep independent subqueries in user order and require complete coverage.
        if len(proposed) == len(split) and all(safe_variant(v, p) for v,p in zip(proposed, split)):
            variants.extend(v for v,p in zip(proposed, split) if v != p)
    else:
        for suggestion in (corrected, variant):
            if (suggestion not in (original, normalized) and
                    protected(suggestion) == base.protected_terms and
                    (safe_variant(suggestion, original) or safe_variant(suggestion, normalized))):
                variants.append(suggestion)
    if label == "list_section" and re.search(r"(?i)\b(?:list|all|show|enumerate|section)\b", original):
        intent = label
    TRACE.set("qwen" if variants else "qwen-no-expansion")
    # Only an equivalent correction may replace the deterministic spelling hint.
    canonical = normalized
    if (safe_variant(corrected, original) and terms(corrected) == terms(normalized)
            and not split):
        canonical = corrected
    return QueryPlan(canonical, intent, tuple(dict.fromkeys(variants))[:2], split,
                     base.protected_terms, expanded if expanded != normalized else "")
