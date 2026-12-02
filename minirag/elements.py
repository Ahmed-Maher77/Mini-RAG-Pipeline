"""Load a PDF into typed elements (title / narrative / list / table), with OCR fallback."""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from functools import lru_cache

import pymupdf as fitz

# Unstructured category -> the four element kinds we keep.
_KIND = {
    "Title": "title",
    "Header": "title",
    "NarrativeText": "narrative",
    "UncategorizedText": "narrative",
    "Text": "narrative",
    "ListItem": "list",
    "Table": "table",
}


@dataclass
class Element:
    kind: str  # title | narrative | list | table
    text: str
    page: int  # 1-based
    source: str
    table_html: str | None = None
    extra: dict = field(default_factory=dict)


class OCRUnavailable(RuntimeError):
    """Raised when neither Tesseract nor RapidOCR is available."""


def ocr_engine() -> str | None:
    """Return the active OCR engine name ('tesseract', 'rapidocr', or None)."""
    if shutil.which("tesseract") is not None:
        return "tesseract"
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return "rapidocr"
    except ImportError:
        return None


@lru_cache(maxsize=1)
def _rapidocr():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def pages_without_text(pdf_path: str, min_chars: int = 20) -> list[int]:
    """1-based page numbers with no usable text layer (scans)."""
    with fitz.open(pdf_path) as doc:
        return [i + 1 for i, p in enumerate(doc) if len(p.get_text().strip()) < min_chars]


def _ocr_image(img) -> str:
    """OCR a PIL image with Tesseract, falling back to RapidOCR if Tesseract is missing."""
    try:
        import pytesseract

        return pytesseract.image_to_string(img).strip()
    except (ImportError, Exception) as exc:
        # Only swallow missing-Tesseract errors; re-raise unexpected failures.
        if not isinstance(exc, ImportError) and type(exc).__name__ != "TesseractNotFoundError":
            raise
    try:
        result, _ = _rapidocr()(img)
    except Exception as e:
        raise OCRUnavailable(f"Tesseract not found and RapidOCR failed: {e}") from e
    if not result:
        return ""
    return "\n".join(line[1] for line in result if len(line) > 1 and line[1]).strip()


def ocr_page(pdf_path: str, page: int, dpi: int = 200) -> str:
    """OCR a single page by rendering it to an image and running Tesseract or RapidOCR."""
    from PIL import Image

    with fitz.open(pdf_path) as doc:
        pix = doc[page - 1].get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    return _ocr_image(img)


def ocr_elements(pdf_path: str, pages: list[int], ocr=ocr_page) -> list[Element]:
    """OCR the given pages; each non-empty paragraph becomes a narrative element."""
    out: list[Element] = []
    for page in pages:
        # Fail visibly rather than silently dropping pages if no OCR engine is
        # available.
        text = ocr(pdf_path, page)
        for para in (p.strip() for p in text.split("\n\n")):
            if para:
                out.append(Element("narrative", para, page, os.path.basename(pdf_path), extra={"ocr": True}))
    return out


def from_unstructured(raw_elements, source: str) -> list[Element]:
    """Convert unstructured elements (objects or LangChain Documents) to Element."""
    out: list[Element] = []
    for el in raw_elements:
        if hasattr(el, "page_content"):  # LangChain Document
            md, text = el.metadata, el.page_content
            category = md.get("category", "NarrativeText")
        else:
            md, text, category = el.metadata.to_dict(), el.text, type(el).__name__
        text = (text or "").strip()
        if not text:
            continue
        out.append(
            Element(
                kind=_KIND.get(category, "narrative"),
                text=text,
                page=int(md.get("page_number") or 1),
                source=source,
                table_html=md.get("text_as_html") if category == "Table" else None,
            )
        )
    return out


def partition_pdf_file(pdf_path: str, ocr=ocr_page) -> list[Element]:
    """Partition with Unstructured (API if UNSTRUCTURED_API_KEY is set, else local),
    then OCR any pages that have no text layer."""
    source = os.path.basename(pdf_path)
    if os.getenv("UNSTRUCTURED_API_KEY"):
        from langchain_unstructured import UnstructuredLoader

        raw = UnstructuredLoader(
            file_path=pdf_path, api_key=os.getenv("UNSTRUCTURED_API_KEY"), partition_via_api=True
        ).load()
    else:
        from unstructured.partition.pdf import partition_pdf

        raw = partition_pdf(filename=pdf_path, strategy="fast", infer_table_structure=True)
    elements = from_unstructured(raw, source)
    have_text = {e.page for e in elements}
    missing = [p for p in pages_without_text(pdf_path) if p not in have_text]
    return sorted(elements + ocr_elements(pdf_path, missing, ocr), key=lambda e: e.page)
