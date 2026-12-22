"""Application-state access for route handlers.

The service is constructed lazily on the first request so importing the
application never touches the database, and tests can inject an isolated
instance via create_app(rag=...).
"""
from fastapi import Request

from rag_core import RagService


def get_rag(request: Request) -> RagService:
    state = request.app.state
    with state.rag_lock:
        if state.rag is None:
            state.rag = RagService()
        return state.rag
