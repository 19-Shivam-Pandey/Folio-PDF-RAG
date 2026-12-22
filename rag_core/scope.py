"""Resolve search constraints once, without mutating the shared index."""
from dataclasses import dataclass
import re

from .chunking import heading
from .config import RagError


@dataclass(frozen=True)
class Scope:
    document_id: str | None = None
    filename: str | None = None
    page_from: int | None = None
    page_to: int | None = None
    section_heading: str | None = None

    def __post_init__(self):
        for value in (self.document_id, self.filename, self.section_heading):
            if value is not None and (not isinstance(value, str) or not value.strip()
                                      or not value.isprintable() or len(value) > 180):
                raise RagError(422, "invalid_input", "Invalid document or section filter.")
        for page in (self.page_from, self.page_to):
            if page is not None and (type(page) is not int or not 1 <= page <= 10000000):
                raise RagError(422, "invalid_input", "Use positive physical page numbers.")
        if self.page_to and self.page_from and self.page_to < self.page_from:
            raise RagError(422, "invalid_input", "The page range is reversed or disjoint.")

    def sql(self):
        # Old scans have preview_only=true. Unknown metadata also fails closed.
        conditions = ["""NOT EXISTS (SELECT 1 FROM scan_text s WHERE s.chunk_id=p.chunk_id
                         AND COALESCE(json_extract(s.metadata,'$.preview_only'),1) != 0)"""]
        values = []
        for field, value in (("p.document_id =", self.document_id),
                             ("d.filename = ", self.filename),
                             ("p.page >=", self.page_from), ("p.page <=", self.page_to)):
            if value is not None:
                conditions.append(field + " ?")
                values.append(value)
        if self.section_heading:
            conditions.append("length(scoped(p.body,m.section_heading))>0")
        return " AND ".join(conditions) or "1", values

    def clip(self, body, title):
        """Keep only lines inside the requested heading, including short multi-section pages."""
        if not self.section_heading:
            return body
        wanted = self.section_heading.casefold()
        active = (title or "").casefold() == wanted
        lines = []
        for line in body.splitlines():
            label = heading(line)
            if label:
                active = label.casefold() == wanted
            if active:
                lines.append(line)
        return "\n".join(lines).strip()


DIRECTIVE = re.compile(
    r'(?:^|(?<=[?.!])\s+)search only\s+"?([^"\r\n]{1,180}?\.(?:pdf|jpe?g|png|txt))"?'
    r'(?:,?\s+pages?\s+(\d{1,8})(?:\s*[-\u2013]\s*(\d{1,8}))?)?(?=$|[.:?!])'
    r'[.:?!]?\s*', re.I)


def resolve(question, filters, index):
    try:
        values = {k: v for k, v in (filters or {}).items() if v is not None}
        scope = Scope(**values)
    except (AttributeError, TypeError):
        raise RagError(422, "invalid_input", "Unknown search filter.") from None
    match = DIRECTIVE.search(question)
    if match:
        name, low, high = match.groups()
        if scope.filename and scope.filename.casefold() != name.casefold():
            raise RagError(422, "invalid_input", "The filename filters disagree.")
        values["filename"] = name
        if low:
            if not int(low) or int(high or low) < int(low):
                raise RagError(422, "invalid_input", "Invalid page range.")
            values["page_from"] = max(int(low), scope.page_from or 1)
            values["page_to"] = min(int(high or low), scope.page_to or 10000000)
        question = (question[:match.start()] + question[match.end():]).strip()
    if not question or re.search(r"\bsearch only\b", question, re.I):
        raise RagError(422, "invalid_input", "Use the filters and include a question.")
    if values.get("filename"):
        matches = [d for d in index.documents()
                   if d["filename"].casefold() == values["filename"].casefold()
                   and (not scope.document_id or d["document_id"] == scope.document_id)]
        if len(matches) > 1:
            raise RagError(409, "ambiguous_filename", "Several files match. Select a document ID.")
        if matches:
            values.update(filename=matches[0]["filename"], document_id=matches[0]["document_id"])
    return question, Scope(**values)
