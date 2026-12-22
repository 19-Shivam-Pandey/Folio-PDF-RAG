"""MiniLM-aware page splitting. Preserve exact substrings rather than decoding IDs."""
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

from huggingface_hub import try_to_load_from_cache
from tokenizers import Tokenizer

from .config import DEFAULT_MODEL, RagError


@lru_cache(maxsize=3)
def load_tokenizer(model):
    try:
        folder = Path(model)
        if not folder.is_dir():
            file = try_to_load_from_cache(model, "tokenizer.json")
            if not isinstance(file, str):
                raise FileNotFoundError
            folder = Path(file).parent
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        tok.no_padding()
        tok.no_truncation()
        limits = []
        for filename, key in [("sentence_bert_config.json", "max_seq_length"),
                              ("tokenizer_config.json", "model_max_length"),
                              ("config.json", "max_position_embeddings")]:
            path = folder / filename
            if path.exists():
                limit = json.loads(path.read_text(encoding="utf8")).get(key)
                if isinstance(limit, int) and 0 < limit < 1_000_000:
                    limits.append(limit)
        capacity = min(limits or [256]) - tok.num_special_tokens_to_add(False)
        return tok, capacity
    except Exception as exc:
        raise RagError(503, "embedding_error", "Missing or invalid local tokenizer.") from exc


def validate(model, size, overlap):
    tok, capacity = load_tokenizer(model)
    if not 0 <= overlap < size <= capacity:
        raise RagError(422, "invalid_input", f"Require 0 <= overlap < size <= {capacity} content tokens.")
    return tok


@dataclass(frozen=True)
class Child:
    start: int
    end: int
    tokens: int


@dataclass(frozen=True)
class Parent:
    text: str
    tokens: int
    title: str | None
    children: tuple[Child, ...]


BULLET = r"[-*+\u2022\u25cf\u25aa\u2013\u2014]"
NUMBERED = r"(?:\d+(?:\.\d+)*[.)]|\d+(?:\.\d+)+)\s+"
VALUE = re.compile(
    r"(?i)\b[a-z]+ \d{1,2}, \d{4}\b|"
    r"(?:(?:USD|INR|GBP|EUR|[$\u00a3\u20ac\u20b9])\s*)?\d+(?:[.,:/-]\d+)*"
    r"(?:\s*(?:%|(?:calendar |business )?(?:days?|hours?|weeks?|months?|years?)\b))?")


def heading(line):
    """Recognize explicit headings and short standalone titles in extracted text."""
    line = " ".join(line.split())
    if not line or re.match(BULLET + r"\s", line):
        return None
    markdown = re.fullmatch(r"#{1,6}\s+(.{1,150}?)\s*#*", line)
    if markdown:
        return markdown[1].rstrip(" :")
    line = re.split(r"[\u2022\u25cf\u25aa]", line, maxsplit=1)[0].strip()
    if "|" in line or " / " in line or not line or not line[0].isalnum():
        return None
    if len(line) > 95 or len(line.split()) > 12 or line.endswith((".", "!", "?")):
        return None
    if (re.match(NUMBERED + r"[A-Z]", line) or line.endswith(":")
            or line.isupper() and any(c.isalpha() for c in line)
            or line.istitle() and len(line) >= 4):
        return line.rstrip(" :") or None
    return None


def sections(text):
    """Hard section cuts precede packing, including headings followed by lists."""
    start, title = 0, None
    previous = ""
    numbered = re.search(r"(?m)^[ \t]*" + NUMBERED + r"[A-Z]", text)
    for match in re.finditer(r"(?m)^[^\r\n]+", text):
        line = match[0].strip()
        label = heading(line)
        if numbered and label and len(label.split()) == 1 and not line.startswith("#"):
            # Some PDF extractors put each word on its own line.
            label = None
        if not label and " / " in previous and re.fullmatch(r"[A-Z][a-z]+(?: +[a-z]+){1,5}", line):
            label = " ".join(line.split())
        if (not label and 1 < len(line) <= 90 and line[0].isupper()
                and (not numbered or " " in line)
                and not line.endswith((".", "!", "?"))
                and re.match(r"\s*" + BULLET + r"\s", text[match.end():match.end()+64])):
            label = " ".join(line.split())
        # A standalone item number followed by its label is an intra-section list.
        if label and not previous.isdecimal():
            prefix = text[start:match.start()].strip()
            banner = title is None and all(" / " in row for row in prefix.splitlines())
            if prefix and not banner:
                yield prefix, title
                start = match.start()
            title = label
        previous = line
    if text[start:].strip():
        yield text[start:].strip(), title


def _units(lo, hi, levels, limit):
    """Descend only into oversized blocks. Return the ends of indivisible units."""
    if hi - lo <= limit:
        yield hi
        return
    if not levels:
        yield from range(lo + 1, hi + 1)
        return
    points = levels[0]
    for i in range(bisect_left(points, lo + 1), bisect_left(points, hi)):
        yield from _units(lo, points[i], levels[1:], limit)
        lo = points[i]
    yield from _units(lo, hi, levels[1:], limit)


def _windows(text, tokenizer, limit, overlap=0):
    """Pack recursive paragraph, list, sentence, word and token units into spans."""
    spans = tokenizer.encode(text, add_special_tokens=False).offsets
    if not spans:
        return
    if len(spans) <= limit:
        yield Child(0, len(text), len(spans))
        return
    offsets = [a for a, _ in spans]
    protected = set()
    for value in VALUE.finditer(text):
        left, right = bisect_left(offsets, value.start()), bisect_left(offsets, value.end())
        protected.update(range(left + 1, right))
    paragraphs, items, sentences, words = [], [], [], []
    for i in range(1, len(spans)):
        if i in protected:
            continue
        prev, cur = spans[i-1][1], offsets[i]
        gap = text[prev:cur]
        if not gap.isspace():
            continue
        words.append(i)
        if re.search(r"\n\s*\n", gap):
            paragraphs.append(i)
        if "\n" in gap and re.match(rf"(?:{BULLET}\s|{NUMBERED}|\|)", text[cur:cur+32]):
            items.append(i)
        if text[prev-1] in ".!?" and not re.search(r"(?:^|\s)\d+\.$", text[max(0, prev-6):prev]):
            sentences.append(i)
    levels = (paragraphs, items, sentences, words)
    ends = list(_units(0, len(spans), levels, limit))
    start = last = 0
    while last < len(spans):
        end = ends[bisect_left(ends, start + limit + 1) - 1]
        # At a subword boundary the isolated substring may tokenize differently.
        while end > last:
            a = 0 if start == 0 else spans[start][0]
            b = len(text) if end == len(spans) else spans[end-1][1]
            count = len(tokenizer.encode(text[a:b], add_special_tokens=False).ids)
            if count <= limit:
                break
            end -= 1
        if end <= last:
            raise ValueError("Cannot fit a single token")
        yield Child(a, b, count)
        if end == len(spans):
            break
        last = end
        following = ends[bisect_left(ends, end + 1)]
        low = max(start + 1, end - overlap, following - limit)
        start = end
        for points in levels:
            j = bisect_left(points, low)
            if j < len(points) and points[j] < end:
                start = points[j]
                break


def page_parents(text, size=200, overlap=30, model=DEFAULT_MODEL, parent_size=800):
    tokenizer = validate(model, size, overlap)
    if not size <= parent_size <= 4096:
        raise ValueError("Invalid parent size")
    for section, title in sections(text):
        for span in _windows(section, tokenizer, parent_size):
            body = section[span.start:span.end]
            children = tuple(_windows(body, tokenizer, size, overlap))
            yield Parent(body, span.tokens, title, children)


def page_chunks(text, size, overlap, model, parent_size=800):
    for parent in page_parents(text, size, overlap, model, parent_size):
        for child in parent.children:
            yield parent.text[child.start:child.end], child.tokens, parent.title


def chunks(text, size=200, overlap=30, model=DEFAULT_MODEL, parent_size=800):
    for piece, _, _ in page_chunks(text, size, overlap, model, parent_size):
        yield piece
