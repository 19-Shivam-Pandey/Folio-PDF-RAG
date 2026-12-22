"""HTTP endpoints. Synchronous inference runs in FastAPI's worker pool."""
from pathlib import Path

from fastapi import APIRouter, Depends, File, Response, UploadFile
from fastapi.responses import FileResponse

from rag_core import RagError, RagService
from rag_core.answers import MODE
from rag_core.cache import STATUS
from rag_core.intent_classifier import INTENT
from rag_core.understanding import TRACE
from .deps import get_rag
from .schemas import ChatRequest, HistoryRequest, MemoryRequest

router = APIRouter()
ROOT = Path(__file__).resolve().parent.parent


@router.get("/", include_in_schema=False)
def home():
    return FileResponse(ROOT / "app" / "static" / "index.html")


@router.get("/samples/{filename}", include_in_schema=False)
def sample(filename: str):
    if filename not in {"travel.pdf", "expenses.pdf", "equipment.pdf"}:
        raise RagError(404, "not_found", "Sample not found.")
    return FileResponse(ROOT / "samples" / filename, media_type="application/pdf")


@router.post("/documents", status_code=201)
def upload_document(file: UploadFile = File(...), rag: RagService = Depends(get_rag)) -> dict:
    cap = rag.settings.max_bytes
    data = file.file.read(cap + 1) if cap else file.file.read()
    return rag.ingest(file.filename or "", data, file.content_type)


@router.get("/documents")
def list_documents(rag: RagService = Depends(get_rag)) -> list[dict]:
    return rag.list_documents()


@router.get("/documents/{document_id}/chunks")
def list_document_chunks(document_id: str, rag: RagService = Depends(get_rag)) -> dict:
    items = rag.list_chunks(document_id)
    return {"items": items, "total": len(items)}


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, rag: RagService = Depends(get_rag)) -> Response:
    rag.delete(document_id)
    return Response(status_code=204)


@router.post("/chat")
@router.post("/ask", include_in_schema=False)
def chat(payload: ChatRequest, response: Response, rag: RagService = Depends(get_rag)) -> dict:
    result = rag.ask(payload.question, payload.conversation_id,
                     payload.filters.model_dump(exclude_none=True) if payload.filters else None,
                     memory_id=payload.memory_id)
    response.headers["X-Cache"] = STATUS.get()
    response.headers["X-Query-Intent"] = INTENT.get()
    response.headers["X-Query-Mode"] = TRACE.get()
    response.headers["X-Answer-Mode"] = MODE.get()
    if result["sources"] and rag.index.uses_ocr(result["sources"]):
        response.headers["X-Source-Text"] = "ocr"
    return result


@router.post("/memory/history")
def history(payload: HistoryRequest, rag: RagService = Depends(get_rag)) -> list[dict]:
    return rag.history(payload.memory_id, payload.filters.model_dump(exclude_none=True) if payload.filters else None)


@router.post("/memory/clear", status_code=204)
def clear_memory(payload: MemoryRequest, rag: RagService = Depends(get_rag)) -> Response:
    rag.clear_memory(payload.memory_id)
    return Response(status_code=204)


@router.get("/health")
def health(rag: RagService = Depends(get_rag)) -> dict:
    return {"status": "ok", "provider": rag.settings.provider,
            "retrieval": rag.settings.retrieval, "answer_style": rag.settings.answer_style}
