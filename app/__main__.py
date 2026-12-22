"""Run the local-only demo with an explicit optional model file."""
import argparse
import logging
from threading import Thread
from dataclasses import replace
from pathlib import Path

import uvicorn

from rag_core import RagService
from .main import create_app


def warmup(rag):
    """Keep the HTTP loop responsive while loading local CPU weights once."""
    try:
        rag.encoder.encode(["warmup"])
        if rag.settings.provider == "local":
            from rag_core.local_qwen import warm_model
            warm_model(rag.settings.llm)
    except Exception as exc:
        logging.getLogger(__name__).warning("Warmup failed (%s). Will retry on demand.", type(exc).__name__)


def main():
    parser = argparse.ArgumentParser(description="Folio PDF workspace on 127.0.0.1")
    parser.add_argument("--qwen", type=Path, help="Use the supported local Qwen GGUF file")
    parser.add_argument("--db", type=Path, help="SQLite file (parent must exist)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.qwen:
        from rag_core._qwen_weights import SHA256, SIZE
        import hashlib
        if (args.qwen.drive.startswith("\\\\") or args.qwen.suffix.lower() != ".gguf"
                or not args.qwen.is_file() or args.qwen.stat().st_size != SIZE):
            parser.error("Supply the supported local .gguf file. See README.md.")
        with args.qwen.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                parser.error("Unsupported Qwen checkpoint. See README.md.")
    rag = RagService(db_path=args.db)
    # Only this instance is affected by the CLI selection.
    if args.qwen:
        rag.settings = replace(rag.settings, provider="local", llm=str(args.qwen.resolve()))
    if rag.settings.preload:
        Thread(target=warmup, args=(rag,), daemon=True).start()
    uvicorn.run(create_app(rag), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
