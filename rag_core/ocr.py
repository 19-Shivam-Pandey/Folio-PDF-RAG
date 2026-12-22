"""Local Windows OCR with a second reading at a different resolution."""
import io
import json
import os
import re
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock

from .config import RagError

LOCK = Lock()
MAX_BYTES = 12 * 1024 * 1024
MAX_PIXELS = 12000000


def _read(image):
    from PIL import ImageOps
    script = Path(__file__).with_name("windows_ocr.ps1").read_text(encoding="utf8")
    with TemporaryDirectory(prefix="folio-scan-") as tmp:
        path = Path(tmp) / "scan.png"
        image = ImageOps.autocontrast(image.convert("L"))
        image.thumbnail((3000, 3000))
        image.save(path)
        try:
            run = subprocess.run(
                [r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
                 "-NoProfile", "-NonInteractive", "-Command", script],
                executable=r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
                env={**{k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP", "WINDIR", "USERPROFILE")
                        if k in os.environ}, "FOLIO_OCR_INPUT": str(path)}, capture_output=True,
                timeout=15, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return {"method": "windows-ocr", "confidence": None, "preview_only": True,
                    "size": list(image.size), "lines": json.loads(run.stdout)}
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise RagError(503, "ocr_error", "Windows OCR is unavailable or timed out.") from exc


def recognize(image):
    """Use only matching readings for evidence. Keep uncertain lines for review."""
    from PIL import Image
    first = _read(image)
    if not first["lines"]:
        return first
    width, height = first["size"]
    resized = image.resize((max(1, width * 4 // 5), max(1, height * 4 // 5)),
                           Image.Resampling.LANCZOS)
    second = _read(resized)
    other = {" ".join(line["text"].split()) for line in second["lines"]}
    for line in first["lines"]:
        text = " ".join(line["text"].split())
        # Isolated table cells and numeric fragments need human review.
        words = re.findall(r"[^\W\d_]+", text)
        line["agreed"] = (text in other and len(words) >= 3 and
                          not re.search(r"[\ufffd|]|(?:\d\s+){2}\d", text))
    return first


def substantial_image(data, number):
    """Ignore tiny decorations on pages with usable native text."""
    import pymupdf
    with LOCK, pymupdf.open(stream=data, filetype="pdf") as doc:
        page = doc[number - 1]
        area = page.rect.get_area()
        return any(pymupdf.Rect(info["bbox"]).get_area() >= 0.08 * area
                   for info in page.get_image_info())


def image_scan(data, suffix, mime):
    from PIL import Image, ImageOps
    kind = "PNG" if suffix == ".png" else "JPEG"
    if len(data) > MAX_BYTES or mime not in (None, "application/octet-stream", "image/" + kind.lower()):
        raise ValueError("Invalid image size or type.")
    with Image.open(io.BytesIO(data), formats=[kind]) as image:
        if image.width * image.height > MAX_PIXELS or max(image.size) > 16000 or getattr(image, 'n_frames', 1) != 1:
            raise ValueError("Image exceeds dimensions.")
        image.verify()
    with Image.open(io.BytesIO(data), formats=[kind]) as image:
        return recognize(ImageOps.exif_transpose(image))


def scan_page(data, number, native):
    """Render the physical page once. Remove lines already present as native text."""
    import pymupdf
    from PIL import Image
    from rapidfuzz.fuzz import partial_ratio
    with LOCK, pymupdf.open(stream=data, filetype="pdf") as doc:
        page = doc[number - 1]
        rect = page.rect
        scale = min(2, 3000 / max(rect.width, rect.height))
        pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    result = recognize(image)
    text = " ".join(native.lower().split())
    if text:
        result["lines"] = [line for line in result["lines"]
                           if not (" ".join(line["text"].lower().split()) in text or
                                   (len(line["text"]) <= len(text) and
                                    partial_ratio(line["text"].lower(), text) >= 96))]
    return result
