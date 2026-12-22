"""Separate independent questions without splitting ordinary noun phrases."""
import re

START = r"(?:what|where|when|who|how|which|why|can|does|do|is|are|list|define|explain)"
BOUNDARY = re.compile(
    rf"(?:,?\s+(?:and|also|and also)\s+|[;?]\s*(?:and\s+)?|,\s+)(?={START}\b)"
    r"|\?\s+(?=\w)", re.I)


def clauses(question):
    parts = BOUNDARY.split(question)
    if len(parts) == 1 and re.match(r"what (?:is|are) ", question, re.I):
        pair = re.split(r"\s+and the\s+", question, flags=re.I)
        if len(pair) == 2 and not re.search(r"\b(?:between|difference|relationship)\b", question, re.I):
            parts = [pair[0], "What is the " + pair[1]]
    if len(parts) == 2:
        # A local antecedent takes precedence over any previous turn.
        entity = re.fullmatch(r"(?:what is|what are|define|explain) (?:the )?([^?;]{2,90})", parts[0], re.I)
        attr = re.fullmatch(r"(what (?:is|are)) (?:its|their) (.+?)[?!.]*", parts[1], re.I)
        if entity and attr and not re.search(r"\b(?:and|or)\b", entity[1], re.I):
            parts[1] = f"{attr[1]} the {attr[2]} of {entity[1]}?"
    return parts


def comparison(question):
    """Recognize two named sides. Leave ambiguous multi-way comparisons intact."""
    text = question.rstrip("?.! ")
    prefix = re.match(
        r"(?:(?:please|can you|could you)\s+)?(?:compare\s+|"
        r"(?:(?:what is|what are|what['\u2019]s|explain)\s+)?(?:the )?differences? between\s+)",
        text, re.I)
    separator = r"\s+(?:vs\.?|versus|compared (?:to|with))\s+"
    if prefix:
        text = text[prefix.end():]
        separator += r"|\s+(?:and|with|to)\s+"
    parts = re.split(separator, text, flags=re.I)
    if len(parts) == 2 and all(0 < len(s) <= 120 and not re.search(r"[,;?]", s) for s in parts):
        left, right = parts
        # "functional and non-functional requirements" shares an explicit noun.
        common = re.fullmatch(r"(?:the )?(non[- ]?)?(\w+) (.+)", right, re.I)
        if common and common[1] and left.lower().removeprefix("the ") == common[2].lower():
            left += " " + common[3]
        return left, right
    return ()
