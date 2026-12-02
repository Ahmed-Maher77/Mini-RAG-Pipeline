import pymupdf as fitz

from minirag.chunking import chunk_elements
from minirag.elements import Element, ocr_elements, pages_without_text
from minirag.retrieval import build_filter, mean, recall_at_k, reciprocal_rank, search

SRC = "doc.pdf"


def test_types_are_kept_and_not_merged():
    els = [
        Element("title", "Intro", 1, SRC),
        Element("narrative", "Some prose.", 1, SRC),
        Element("list", "- a", 1, SRC),
        Element("table", "h1 | h2\n1 | 2", 1, SRC, table_html="<table></table>"),
    ]
    docs = chunk_elements(els)
    assert [d.metadata["element_type"] for d in docs] == ["narrative", "list", "table"]
    assert all(d.metadata["section_title"] == "Intro" for d in docs)
    assert docs[2].metadata["table_html"] == "<table></table>"
    assert docs[2].page_content == "h1 | h2\n1 | 2"


def test_page_and_source_metadata():
    docs = chunk_elements([Element("narrative", "a", 1, SRC), Element("narrative", "b", 2, SRC)])
    assert [(d.metadata["page"], d.metadata["source"]) for d in docs] == [(1, SRC), (2, SRC)]


def test_large_table_splits_with_repeated_header():
    rows = "\n".join(f"row{i} | value{i}" for i in range(50))
    docs = chunk_elements([Element("table", "name | val\n" + rows, 3, SRC)], chunk_size=200)
    assert len(docs) > 1
    assert all(d.page_content.startswith("name | val") for d in docs)
    assert all(d.metadata["element_type"] == "table" and len(d.page_content) <= 200 for d in docs)


def test_chunk_size_respected_for_long_prose():
    docs = chunk_elements([Element("narrative", "word " * 1000, 1, SRC)], 300, 50)
    assert len(docs) > 1 and all(len(d.page_content) <= 300 for d in docs)


def _pdf(path, texts):
    doc = fitz.open()
    for t in texts:
        page = doc.new_page()
        if t:
            page.insert_text((72, 72), t)
    doc.save(path)
    doc.close()


def test_detects_pages_without_text_layer_and_ocrs_them(tmp_path):
    pdf = str(tmp_path / "scan.pdf")
    _pdf(pdf, ["This page has a real text layer for sure.", ""])
    assert pages_without_text(pdf) == [2]
    els = ocr_elements(pdf, [2], ocr=lambda p, n: "first para\n\nsecond para")
    assert [(e.text, e.page, e.extra["ocr"]) for e in els] == [
        ("first para", 2, True),
        ("second para", 2, True),
    ]


def test_filter_building():
    assert build_filter() is None
    f = build_filter(source="a.pdf", element_type="table", page=4)
    assert {c.key for c in f.must} == {"metadata.source", "metadata.element_type", "metadata.page"}


def test_search_passes_metadata_filter_to_vector_store():
    class Store:
        def similarity_search(self, query, k, filter):
            self.call = (query, k, filter)
            return ["result"]

    store = Store()
    assert search(store, "query", k=5, source=SRC, element_type="table", page=3) == ["result"]
    query, k, f = store.call
    assert (query, k) == ("query", 5)
    assert {condition.key for condition in f.must} == {
        "metadata.source", "metadata.element_type", "metadata.page"
    }


def test_metrics():
    assert reciprocal_rank(["x", "y", "z"], {"z"}) == 1 / 3
    assert reciprocal_rank(["x"], {"q"}) == 0.0
    assert recall_at_k(["x", "y", "z"], {"z"}, 2) == 0.0
    assert recall_at_k(["x", "y", "z"], {"z"}, 3) == 1.0
    assert mean([1, 0]) == 0.5


def test_missing_tesseract_fails_visibly_instead_of_dropping_pages(tmp_path):
    import pytest
    from minirag.elements import OCRUnavailable

    def no_tesseract(path, page):
        raise OCRUnavailable('no tesseract')

    with pytest.raises(OCRUnavailable, match="no tesseract"):
        ocr_elements('x.pdf', [1, 2], ocr=no_tesseract)



def test_rapidocr_fallback_recovers_text_from_rendered_image(tmp_path, monkeypatch):
    import io
    import pytesseract
    from PIL import Image, ImageDraw, ImageFont
    from minirag.elements import ocr_page

    img = Image.new("RGB", (480, 120), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=32)
    draw.text((20, 35), "Scanned invoice 42", fill="black", font=font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    pdf = str(tmp_path / "scanned.pdf")
    doc = fitz.open()
    page = doc.new_page(width=480, height=120)
    page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(pdf)
    doc.close()

    def raise_missing(*args, **kwargs):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "image_to_string", raise_missing)

    assert pages_without_text(pdf) == [1]
    recovered = ocr_page(pdf, 1)
    assert "Scanned" in recovered
    assert "42" in recovered
