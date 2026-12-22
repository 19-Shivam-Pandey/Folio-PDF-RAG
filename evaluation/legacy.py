"""Frozen 110-word baseline for benchmarking only."""
import re


def chunks(text, size=110, overlap=20):
    if not 0 <= overlap < size:
        raise ValueError("Expected 0 <= overlap < size")
    words = list(re.finditer(r"\S+", text))
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        if end < len(words):
            # Avoid selecting a clipped fact when its last words fall in the overlap.
            for boundary in range(end, max(start + overlap, end - overlap - 1), -1):
                if words[boundary - 1].group().endswith((".", "!", "?")):
                    end = boundary
                    break
        yield text[words[start].start():words[end - 1].end()]
        if end == len(words):
            break
        start = max(start + 1, end - overlap)
        # Skip a partial leading sentence only if fully covered by the prior chunk.
        for boundary in range(start, end):
            if words[boundary - 1].group().endswith((".", "!", "?")):
                start = boundary
                break


