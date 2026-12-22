"""Turn a PDF, image or text file into page-local passages. No files are saved."""
import io
import re
from pathlib import PureWindowsPath

from pypdf import PdfReader

from .chunking import chunks, page_parents
from .config import DEFAULT_MODEL, RagError

MAX_BYTES = 0  # No cap by default. Per-service settings can opt into a limit.


class InvalidPDF(ValueError):
    pass


def extract(name, mime, data, *, max_pages=0, max_chars=0, size=200, overlap=30,
            model=DEFAULT_MODEL, details=None, scans=None, parents=None, parent_size=800):
    name = PureWindowsPath(name or "").name
    if isinstance(mime, str):
        mime = mime.partition(";")[0].strip().lower()
    suffix = PureWindowsPath(name).suffix.lower()
    passages = []
    total = 0

    def append_text(page, body, metadata=None):
        """Keep native, agreed and review-only text in separate chunks."""
        nonlocal total
        total += len(body)
        if max_chars and total > max_chars:
            raise InvalidPDF(f"Limit exceeded: {max_chars:,} extracted characters.")
        if not re.search(r"[^\W_]", body):
            return
        first = len(passages)
        for parent in page_parents(body, size, overlap, model, parent_size):
            if parents is not None:
                parents.append((page, parent))
            for child in parent.children:
                if metadata is not None:
                    scans[len(passages)] = metadata if len(passages) == first else {**metadata, "lines": []}
                passages.append((page, parent.text[child.start:child.end]))
                if details is not None:
                    details.append((child.tokens, parent.title))

    def append_scan(page, result):
        from itertools import groupby
        for agreed, group in groupby(result["lines"], key=lambda line: line.get("agreed", False)):
            lines = list(group)
            append_text(page, "\n".join(line["text"] for line in lines),
                        {**result, "lines": lines, "preview_only": not agreed})

    if not name or len(name) > 180 or not name.isprintable():
        raise InvalidPDF("Invalid filename.")
    if suffix == ".txt":
        try:
            body = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise InvalidPDF("Text files must use UTF-8.") from exc
        if (mime not in (None, "text/plain", "application/octet-stream") or
                body.lstrip().startswith("%PDF-") or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", body)):
            raise InvalidPDF("Expected a plain UTF-8 text file.")
        append_text(1, body)
        if not passages:
            raise InvalidPDF("The text file is empty.")
        return name, 1, passages
    if suffix in {".jpg", ".jpeg", ".png"}:
        if scans is None:
            raise InvalidPDF("Image processing requires Windows OCR. Check RAG_OCR.")
        try:
            from .ocr import image_scan
            metadata = image_scan(data, suffix, mime)
        except RagError:
            raise
        except ImportError as exc:
            raise RagError(503, "ocr_error", "Image processing requires Pillow.") from exc
        except Exception as exc:
            raise InvalidPDF("Invalid image. Use PNG or JPEG up to 12 MiB and 12 megapixels.") from exc
        append_scan(1, metadata)
        if not passages:
            raise InvalidPDF("No readable text in this image.")
        return name, 1, passages
    if (not name[:-4].strip() or not name.lower().endswith(".pdf") or len(name) > 180
            or not name.isprintable() or mime not in
            (None, "application/pdf", "application/octet-stream")):
        raise InvalidPDF("Upload a .pdf file with a valid filename and PDF content type.")
    if not data:
        raise InvalidPDF("The uploaded file is empty.")
    if not data.startswith(b"%PDF-"):
        raise InvalidPDF("Missing PDF signature.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise InvalidPDF("Encrypted PDFs are unsupported.")
        count = len(reader.pages)
        if max_pages and count > max_pages:
            raise InvalidPDF(f"Limit exceeded: {max_pages:,} pages.")
        scanned = 0
        for page, obj in enumerate(reader.pages, 1):
            text = obj.extract_text() or ""
            usable = bool(re.search(r"[^\W_]", text)) and "\ufffd" not in text
            if usable:
                append_text(page, text)
            if scans is None:
                if not usable:
                    append_text(page, text)
                continue
            # A blank page has no image or drawing to recognize. A native page
            # with no raster content stays on the original extraction path.
            if usable and not len(obj.images):
                continue
            if not usable and obj.get("/Contents") is None:
                continue
            from .ocr import MAX_BYTES as scan_limit, scan_page, substantial_image
            try:
                if usable and not substantial_image(data, page):
                    continue
                if scanned >= 10 or len(data) > scan_limit:
                    if usable:
                        continue
                    raise InvalidPDF("OCR supports up to ten rendered pages and 12 MiB.")
                scanned += 1
                append_scan(page, scan_page(data, page, text if usable else ""))
            except (ImportError, RagError) as exc:
                if usable:
                    continue
                raise RagError(503, "ocr_error", "Scanned PDFs need Windows OCR, Pillow and PyMuPDF.") from exc
    except (InvalidPDF, RagError):
        raise
    except Exception as exc:
        raise InvalidPDF("Cannot read this PDF. Check for damage or export it again.") from exc
    if not passages:
        raise InvalidPDF("No extractable text. Supply a text PDF or run OCR first.")
    return name, count, passages
