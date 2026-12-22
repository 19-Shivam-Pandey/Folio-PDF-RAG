"""Conservative query plans. Rewrites suggest searches and never become evidence."""
from contextvars import ContextVar
from dataclasses import dataclass
import logging
from time import perf_counter

from .context_validator import terms
from .intent_classifier import classify
from .query_decomposer import clauses
from .query_rewriter import definitions, expand_glossary, protected, safe_variant
from .local_qwen import rewrite

TRACE = ContextVar("query_mode", default="bypass")
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryPlan:
    corrected_query: str
    intent: str
    expanded_queries: tuple[str, ...]
    sub_questions: tuple[str, ...]
    protected_terms: tuple[str, ...]
    glossary_query: str = ""


def plan(settings, original, normalized, pages):
    """Generate a guarded structured plan or use the conservative local parse."""
    parts = clauses(original)
    split = tuple(parts) if len(parts) > 1 else ()
    intent = classify(original)
    glossary = definitions(original, pages)
    expanded = expand_glossary(normalized, glossary)
    variants = [expanded] if expanded != normalized else []
    base = QueryPlan(normalized, intent, tuple(variants), split, protected(original),
                     expanded if variants else "")
    path = settings.local_model or (settings.llm if settings.provider == "local" else "")
    if not path or len(original) > 300 or "<|" in original:
        TRACE.set("rules")
        return base
    start = perf_counter()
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
    TRACE.set("qwen" if variants else "qwen-no-expansion")
    # Only an equivalent correction may replace the deterministic spelling hint.
    canonical = normalized
    if (safe_variant(corrected, original) and terms(corrected) == terms(normalized)
            and not split):
        canonical = corrected
    return QueryPlan(canonical, intent, tuple(dict.fromkeys(variants))[:2], split,
                     base.protected_terms, expanded if expanded != normalized else "")
