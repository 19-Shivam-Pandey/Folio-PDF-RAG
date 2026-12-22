"""Application factory, error mapping, and process entry point."""
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi.staticfiles import StaticFiles

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_core import RagError, RagService

from .routes import router

log = logging.getLogger("app.main")


def _validation_response(exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.get("loc", ())) or "request"
        detail = f"Invalid request payload at {location}: {first.get('msg', 'Invalid value.')}"
    else:
        detail = "Invalid request payload."
    return JSONResponse(status_code=422, content={"detail": detail, "code": "invalid_input"})


def create_app(rag=None) -> FastAPI:
    """Build the API.

    ``rag`` injects a pre-configured service (tests pass an instance bound to
    a temporary database); when omitted, the service is created on startup from environment settings.
    """
    @asynccontextmanager
    async def lifespan(application):
        if application.state.rag is None:
            application.state.rag = RagService()
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="Folio PDF RAG API",
        docs_url=None, redoc_url=None,
        version="1.0.0",
        description="Upload PDF documents and ask grounded questions with page-level citations.",
    )
    app.state.rag = rag
    app.state.rag_lock = threading.Lock()

    @app.exception_handler(RagError)
    async def on_rag_error(request: Request, exc: RagError) -> JSONResponse:
        log.warning("%s -> %s (%s)", request.method,
                    exc.status_code, exc.code)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "code": exc.code},
        )

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _validation_response(exc)

    @app.exception_handler(StarletteHTTPException)
    async def on_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc.detail), "code": "http_error"},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def on_unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled error on %s (%s)", request.method, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error.", "code": "internal_error"},
        )

    @app.middleware("http")
    async def local_content(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        return response

    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    app.include_router(router)
    return app


app = create_app()
