"""Environment settings. Hosted inference requires explicit opt-in."""
import math
import os
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pathlib import Path

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM = "nvidia/nemotron-3.5-lightning-30b-a3b"
ROOT = Path(__file__).resolve().parent.parent


class RagError(Exception):
    def __init__(self, status_code, code, detail):
        super().__init__(detail)
        self.status_code = status_code
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class Settings:
    db: Path
    model: str
    top_k: int
    min_score: float
    provider: str
    llm: str
    api_base: str = ""
    api_key: str = field(default="", repr=False)
    preload: bool = True
    max_pages: int = 0
    max_chars: int = 0
    max_file_mb: int = 0
    chunk_size: int = 200
    chunk_overlap: int = 30
    retrieval: str = "hybrid"
    reranker: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    context: bool = False
    ocr: bool = os.name == "nt"
    timeout: float = 45.0
    fallback: str = "error"
    local_model: str = ""
    cache: str = "memory"
    cache_ttl: int = 300
    redis_port: int = 6379
    query_mode: str = 'off'
    answer_style: str = "extractive"
    parent_size: int = 800

    @property
    def chunk_profile(self):
        return f"structure-v2:{self.parent_size}:{self.chunk_size}:{self.chunk_overlap}"

    @property
    def max_bytes(self):
        return self.max_file_mb * 1024 * 1024

    @classmethod
    def read(cls, db_path):
        path = ROOT / ".env"
        try:
            values = dotenv_values(path, interpolate=False) if path.is_file() else {}

            def get(name, default=""):
                return (os.getenv(name, values.get(name)) or default).strip()

            size = int(get("RAG_CHUNK_SIZE", "200"))
            overlap = int(get("RAG_CHUNK_OVERLAP", "30"))
            model = get("RAG_EMBED_MODEL", DEFAULT_MODEL)
            from .chunking import validate
            validate(model, size, overlap)
            parent = int(get("RAG_PARENT_SIZE", "800"))
            if not size <= parent <= 4096:
                raise RagError(422, "invalid_input", "Parent size must be between the child size and 4096.")
            pages = int(get("RAG_MAX_PAGES", "0"))
            chars = int(get("RAG_MAX_CHARS", "0"))
            file_mb = int(get("RAG_MAX_FILE_MB", "0"))
            if min(pages, chars, file_mb) < 0:
                raise ValueError
            retrieval = get("RAG_RETRIEVAL", "hybrid").lower()
            if retrieval not in {"dense", "hybrid"}:
                raise ValueError
            reranker = get("RAG_RERANK_MODEL", cls.reranker)
            k = int(get("RAG_TOP_K", "4"))
            score = float(get("RAG_MIN_SCORE", "0.28"))
            preload = get("RAG_PRELOAD", "true").lower()
            if not (1 <= k <= 12 and math.isfinite(score) and 0 <= score <= 1):
                raise ValueError
            default_mode = "weak" if get("RAG_PROVIDER", "offline").lower() == "local" else "off"
            query_mode = get("RAG_QUERY_MODE", default_mode).lower()
            if query_mode not in {"off", "weak", "always"}:
                raise ValueError
            answer_style = get("RAG_ANSWER_STYLE", "extractive").lower()
            if answer_style not in {"extractive", "generative"}:
                raise ValueError
            cache = get("RAG_CACHE", "memory").lower()
            ttl = int(get("RAG_CACHE_TTL", "300"))
            port = int(get("RAG_REDIS_PORT", "6379"))
            if cache not in {"memory", "redis", "off"} or not 1 <= ttl <= 86400 or not 1 <= port <= 65535:
                raise ValueError
            timeout = float(get("RAG_TIMEOUT_SECONDS", "45"))
            fallback = get("RAG_HOSTED_FALLBACK", "error").lower()
            if not 0 < timeout <= 120 or fallback not in {"error", "extractive", "local"}:
                raise ValueError
            ocr = get("RAG_OCR", "auto").lower()
            if ocr not in {"off", "auto", "windows"}:
                raise ValueError
            context = get("RAG_CONTEXT", "false").lower()
            if context not in {"true", "false"} or preload not in {"true", "false"}:
                raise ValueError
            provider = get("RAG_PROVIDER", "offline").lower()
            if provider not in {"offline", "local", "nvidia", "groq", "compatible"}:
                raise RagError(422, "invalid_input", "Unknown RAG_PROVIDER.")
            base = get("RAG_API_BASE").rstrip("/")
            key = ""
            if provider in {"nvidia", "groq", "compatible"}:
                key = get("RAG_API_KEY")
                if provider != "compatible":
                    if base:
                        raise RagError(422, "invalid_input", "Use RAG_PROVIDER=compatible for a custom API base.")
                    if not key:
                        key = get(provider.upper() + "_API_KEY")
                else:
                    url = urlsplit(base)
                    loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
                    if (not url.hostname or url.username is not None or url.query or url.fragment
                            or url.port == 0 or "\\" in base or any(c.isspace() for c in base)
                            or not (url.scheme == "https" or (loopback and url.scheme == "http"))):
                        raise RagError(422, "invalid_input", "Set a valid HTTPS or loopback RAG_API_BASE.")
            llm = get("RAG_LLM_MODEL", DEFAULT_LLM if provider == "nvidia" else "")
            db = ROOT / (db_path or get("RAG_DB_PATH", "rag.sqlite3"))
            return cls(db, model, k, score, provider, llm,
                       base, key, preload == "true", pages, chars, file_mb, size, overlap, retrieval, reranker, context == 'true',
                       ocr == 'windows' or (ocr == 'auto' and os.name == 'nt'),
                       timeout, fallback, get("RAG_LOCAL_MODEL"), cache, ttl, port, query_mode,
                       answer_style, parent)
        except (ValueError, OSError, UnicodeError):
            raise RagError(422, "invalid_input", "Invalid RAG configuration. Check .env.") from None
