"""Compatibility imports for the original retrieval API."""
from .reranker import Reranker
from .retriever import fuse, retrieve

__all__ = ["Reranker", "fuse", "retrieve"]
