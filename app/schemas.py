"""Request payloads.

Semantic validation (question length, conversation-ID rules, PDF rules)
lives in rag_core so the contract has a single source of truth; the schemas
here only enforce presence and JSON types.
"""
from pydantic import BaseModel


class SearchFilters(BaseModel, extra="forbid", strict=True):
    document_id: str | None = None
    filename: str | None = None
    page_from: int | None = None
    page_to: int | None = None
    section_heading: str | None = None


class ChatRequest(BaseModel):
    filters: SearchFilters | None = None
    question: str
    conversation_id: str | None = None
