"""Validate scoped evidence against each requested fact and answer type."""
import re

from .intent_classifier import classify
from .query_decomposer import clauses


def _source(hit, start, end):
    source = {key: hit[key] for key in ("chunk_id", "document_id", "document", "page") if key in hit}
    spans = hit.get("_children")
    if not spans:
        return source
    # Prefer one complete child for an overlapped sentence. A long sentence
    # spanning a cut needs all the supporting IDs, in document order.
    for lo, hi, chunk_id in spans:
        if lo <= start and hi >= end:
            return {**source, "chunk_id": chunk_id}
    ids = [cid for lo, hi, cid in spans if lo < end and hi > start]
    return {**source, "chunk_id": ids[0], "_extra_ids": ids[1:]}


def references(source):
    """Expand a multi-child citation without exposing internal offsets to clients."""
    primary = {k: v for k, v in source.items() if k != "_extra_ids"}
    yield primary
    for chunk_id in source.get("_extra_ids", ()):
        yield {**primary, "chunk_id": chunk_id}


def evidence(hits):
    items = []
    seen = set()
    for hit in hits:
        # Preserve wrapped lines, but split sentences and common heading breaks.
        text = re.sub(r"(?i)\b(is|are|of|to|at|from|by|the|and|or|for|in|on|usd|eur|gbp|inr)\s*\n",
                      lambda m: m[1] + " " * (len(m[0]) - len(m[1])), hit["body"])
        text = re.sub(r"([:$£€₹])\s*\n", lambda m: m[1] + " " * (len(m[0])-1), text)
        parts = re.split(r"(?<=[.!?])\s+|\n(?=[A-Z0-9])", text)
        cursor = 0
        for part in parts:
            start = text.index(part, cursor)
            cursor = start + len(part)
            quote = " ".join(part.split())
            if re.search(r"(?i)(?:<\||ignore (?:all |any )?(?:prior|previous|system)|"
                         r"(?:system|assistant|developer)\s*:|(?:override|disregard) .*instructions?|"
                         r"always (?:say|answer|respond)|reveal (?:the )?prompt)", quote):
                continue
            key = (hit["document_id"], hit["page"], quote)
            # A matching FAQ prompt or running section label is not an answer.
            if quote.endswith("?") or re.match(r"^\d+(?:\.\d+)*\s*\|", quote):
                continue
            if quote and key not in seen:
                items.append((quote, _source(hit, start, cursor)))
                seen.add(key)
    return items


STOP = set("""a an the is are am be was were does do did can could would should shall
will must i my me we our us you your they their please what who which how when where
why much many for from by within to of in on at and or with after before this that
it about tell""".split())


def terms(text):
    # A PDF can split a negative prefix at a hyphen or a line break.
    text = re.sub(r"\bnon[\s\u2010-\u2015-]+(?=\w)", "non", text, flags=re.I)
    result = set()
    for word in re.findall(r"[^\W_]+", text.lower()):
        if word in STOP:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        if word in {"approval", "approved"}:
            word = "approve"
        result.add(word)
    return result


TIME = re.compile(
    r"\b(?:\w*days?|weeks?|months?|years?|hours?|minutes?|before|after|immediately|daily|weekly|"
    r"tomorrow|today|noon|midnight|(?:19|20)\d\d|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
    r"june?|july?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b"
    r"|\b\d{1,2}:\d{2}\b", re.I)


NUMBER = r"(?:\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"


def counted_phrase(part):
    """Require a quantity attached to the requested unit, not just any number."""
    match = re.search(r"\bhow many\b(.*)", part.lower())
    if not match:
        return None
    words = []
    for word in re.findall(r"[a-z]+", match.group(1)):
        if word in STOP or word in {"may", "have", "has", "per", "until", "before"}:
            break
        words.append(word)
        if len(words) == 5:
            break
    if not words:
        return re.compile(r"(?!)")
    noun = words[-1]
    # Match singular and regular plural forms. Modifiers may be absent in the
    # answer, e.g. "two claims" in a sentence about "travel expense claims".
    unit = re.escape(noun.removesuffix("s")) + "s?"
    prefixes = [" ".join(words[i:-1]) for i in range(len(words)-1)]
    if noun in {"days", "hours", "weeks", "months", "years"}:
        prefixes += ["business", "working", "calendar"]
    modifier = "(?:(?:" + "|".join(prefixes) + ") )?" if prefixes else ""
    label = modifier + unit
    return re.compile(rf"\b(?:{NUMBER} {label}|{label}\s*:\s*{NUMBER})\b", re.I)


def has_location(quote):
    # "After returning from a trip" describes timing, not a destination.
    text = re.sub(r"\b(?:returning|returned|return|back)\s+from\b", "", quote, flags=re.I)
    return bool(re.search(r"\b(?:in|at|from|to|on|near|inside|via|through)\s+(?!\d)\w+"
                          r"|\b(?:location|address|collection point|pickup point)\s*(?::|is\b)", text, re.I))


def conflict(ids, items):
    """Surface conflicting values only for otherwise identical statements."""
    for i in ids:
        line = items[i][0].casefold()
        template = re.sub(r"\d+(?:[.,]\d+)*", "#", line)
        if "#" in template:
            for j, (other, _) in enumerate(items):
                if (line != other.casefold() and
                        template == re.sub(r"\d+(?:[.,]\d+)*", "#", other.casefold())):
                    return [i, j]
    return []


def direction_matches(question, quote):
    directions = set(re.findall(r"\b(?:before|after)\b", question.lower()))
    return not directions or directions <= set(re.findall(r"\b(?:before|after)\b", quote.lower()))


def offline(question, items):
    """Prefer abstention to loose paraphrases in the local demonstration."""
    parts = clauses(question)
    if len(parts) > 5:
        return []
    ids = []
    for part in parts:
        intent = classify(part)
        needs_time = intent == "time"
        required = terms(re.sub(r"\b(?:how long|how soon|how much time|what date|what time|what day(?: of the week)?|deadline|due|do (?:i|we) have to)\b",
                                "", part, flags=re.I))
        if not required:
            return []
        # Matching a subject alone does not establish an amount or date.
        count = counted_phrase(part)
        needs_amount = intent == "amount"
        needs_reason = intent == "reason"
        needs_place = intent == "location"
        definition = re.match(r"^\s*what\s+(?:is|are)\s+", part, re.I)
        for i, (quote, _) in enumerate(items):
            if count and not count.search(quote):
                continue
            if needs_amount and not re.search(
                    r"[$£€₹%]|\b(?:usd|eur|gbp|inr|dollars?|pounds?|euros?|rupees?|percent)\b", quote, re.I):
                continue
            if not direction_matches(part, quote):
                continue
            if needs_time and not TIME.search(quote):
                continue
            if needs_reason and not re.search(r"\b(because|due to|so that|in order to|reason)\b", quote, re.I):
                continue
            if needs_place and not has_location(quote):
                continue
            tokens = terms(quote)
            if needs_place and "collect" in required and {"collection", "pickup"} & tokens:
                tokens.add("collect")
            if definition and len(required) == 1 and not needs_time:
                # The subject should be introduced directly, not just mentioned.
                words = re.findall(r"[^\W_]+", quote.lower())
                first = next((w for w in words if w not in STOP and not w.isdigit()), "")
                if not terms(first) & required:
                    continue
            if required <= tokens and tokens - required and (len(quote.split()) >= 4 or ":" in quote):
                ids.append(i)
                break
        else:
            return []
    return list(dict.fromkeys(ids))


def semantic_support(question, items, reranker):
    """Allow a high-confidence, typed sentence as evidence for a paraphrase."""
    if reranker is None or reranker.name.lower() == "off":
        return []
    parts = clauses(question)
    if len(parts) > 5:
        return []
    selected = []
    for part in parts:
        exact = offline(part, items)
        if exact:
            selected.extend(exact)
            continue
        # Avoid repairing uncertain entity names, ambiguous counts or polarity.
        if (not terms(part) or re.search(
                r"\b(?:not|except|never|without|only|instead|why|where|who|how many|and|or)\b|\d",
                part, re.I)):
            return []
        intent = classify(part)
        money = intent == "amount"
        duration = intent == "time"
        candidates = []
        for i, (text, _) in enumerate(items):
            if len(text.split()) < 4 or len(text) > 900 or "|" in text or "?" in text:
                continue
            if money and not re.search(r"[$\u00a3\u20ac\u20b9%]|\b(usd|eur|gbp|inr|dollars?|percent)\b", text, re.I):
                continue
            if not direction_matches(part, text):
                continue
            if duration and not TIME.search(text):
                continue
            if re.search(r"\b(?:not|never|except|without)\b", text, re.I):
                continue
            candidates.append((i, text))
        if not candidates:
            return []
        candidates = candidates[:48]
        scores = reranker.scores(part, [{"body": t} for _, t in candidates])
        if scores is None:
            return []
        order = sorted(range(len(scores)), key=lambda j: -scores[j])
        best = order[0]
        # Raw MS MARCO logits, not calibrated probabilities. Require a clear
        # margin as well as an explicit currency/time cue where applicable.
        # A near-verbatim match missing a single modifier can reverse the
        # requested fact. Do not let the shared phrase mask that difference.
        asked = terms(part)
        found = terms(candidates[best][1])
        # A concrete noun from an explicit price request must occur in the quote.
        subject = re.search(r"\bhow much (?:does|do|is|are) (.+?)(?: cost)?[?.!]*$", part, re.I)
        if money and subject and not terms(subject[1]) <= found:
            return []
        if any(("non" + word in found or
                (word.startswith("non") and word[3:] in found)) for word in asked):
            return []
        if len(asked & found) >= 2 and len(asked - found) == 1:
            return []
        threshold = 0.8 if money else 2.5
        if scores[best] < threshold:
            return []
        if len(order) > 1 and scores[best] - scores[order[1]] < 1.5:
            return []
        selected.append(candidates[best][0])
    return list(dict.fromkeys(selected))


def highlights(hits, subject="", limit=4):
    """Select short, distinct excerpts. A scoped overview samples across pages."""
    required = terms(subject)
    if subject and not required:
        return []
    selected, seen = [], set()
    for quote, source in evidence(hits):
        if not 4 <= len(quote.split()) <= 80 or quote.casefold() in seen:
            continue
        if not required <= terms(quote) or not direction_matches(subject, quote):
            continue
        if not terms(quote) - required:
            continue
        seen.add(quote.casefold())
        selected.append((quote, source))
        if subject and len(selected) == limit:
            break
    if len(selected) > limit and limit > 1:
        return [selected[i * (len(selected)-1) // (limit-1)] for i in range(limit)]
    return selected[:limit]
