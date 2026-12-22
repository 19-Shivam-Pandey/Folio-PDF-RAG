"""MiniLM-aware page splitting. Preserve exact substrings rather than decoding IDs."""
from bisect import bisect_left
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


def heading(line):
    line = " ".join(line.split()).strip(" :")
    if " / " in line or "|" in line:
        return None
    if not line or len(line) > 95 or len(line.split()) > 10 or line.endswith((".", "!", "?")):
        return None
    if (re.match(r"^(?:\d+[.)]|\d+(\.\d+)+)\s+[A-Z]", line)
            or (line.isupper() and len(line) >= 4 and any(c.isalpha() for c in line))
            or line.istitle() and len(line) >= 5):
        return line
    return None


def boundary(levels, low, high):
    """Recursively lower the priority from headings to token breaks."""
    if not levels:
        return high
    points = levels[0]
    pos = bisect_left(points, high + 1) - 1
    if pos >= 0 and points[pos] >= low:
        return points[pos]
    return boundary(levels[1:], low, high)


def page_chunks(text, size, overlap, model):
    tok = validate(model, size, overlap)
    spans = tok.encode(text, add_special_tokens=False).offsets
    if not spans:
        return
    positions = [a for a, _ in spans]
    headings, paragraphs, sentences, words = {}, [], [], []
    for line in re.finditer(r"(?m)^[^\r\n]+", text):
        title = heading(line[0])
        if title:
            headings[bisect_left(positions, line.start())] = title
    protected = set()
    for match in re.finditer(
            r"(?i)(?:(?:USD|INR|GBP|EUR|[$\u00a3\u20ac])\s*)?\d+(?:[.,:/-]\d+)*"
            r"(?:\s*(?:%|(?:calendar |business )?(?:days?|hours?|weeks?|months?|years?)\b))?"
            r"|\b[A-Z][a-z]+ \d{1,2}, \d{4}\b", text):
        protected.update(range(bisect_left(positions, match.start()) + 1,
                               bisect_left(positions, match.end())))
    for i in range(1, len(spans)):
        if i in protected:
            continue
        prev, cur = spans[i-1][1], positions[i]
        gap = text[prev:cur]
        if gap and gap.isspace():
            words.append(i)
            if re.search(r"\n\s*\n", gap):
                paragraphs.append(i)
            if text[prev-1] in ".!?" and not re.search(r"(?:^|\s)\d+\.$", text[max(0, prev-6):prev]):
                sentences.append(i)
    titles = sorted(headings)
    levels = (titles, paragraphs, sentences, words)
    start, last = 0, 0
    seen = set()
    while start < len(spans):
        end = min(start + size, len(spans))
        if end < len(spans):
            floor = max(last + 1, start + size // 2, start + overlap + 1)
            end = boundary(levels, floor, end)
        # Re-tokenizing a substring starting inside a word can change its count.
        while end > start:
            piece = text[positions[start]:spans[end-1][1]]
            count = len(tok.encode(piece, add_special_tokens=False).ids)
            if count <= size:
                break
            end -= 1
        if end <= last:
            if start < last:
                start = last
                continue
            raise ValueError("Cannot fit a single token")
        active = bisect_left(titles, last + 1) - 1
        title = headings[titles[active]] if active >= 0 else None
        if title is None and titles and titles[0] < end:
            title = headings[titles[0]]
        key = " ".join(piece.split())
        if key and key not in seen:
            seen.add(key)
            yield piece, count, title
        if end == len(spans):
            break
        last = end
        low = max(start + 1, end - overlap)
        # Prefer starting the overlap on a complete sentence or word.
        start = end
        for points in levels:
            j = bisect_left(points, low)
            if j < len(points) and points[j] < end:
                start = points[j]
                break


def chunks(text, size=200, overlap=30, model=DEFAULT_MODEL):
    for piece, _, _ in page_chunks(text, size, overlap, model):
        yield piece
