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


def test_ocr_unavailable_error_propagates_instead_of_dropping_pages(tmp_path):
    import pytest
    from minirag.elements import OCRUnavailable

    def no_engine(path, page):
        raise OCRUnavailable('no ocr engine')

    with pytest.raises(OCRUnavailable, match="no ocr engine"):
        ocr_elements('x.pdf', [1, 2], ocr=no_engine)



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


def test_consecutive_titles_are_all_kept():
    els = [
        Element("title", "Chapter 1", 1, SRC),
        Element("title", "Intro", 1, SRC),
        Element("narrative", "Body", 1, SRC),
    ]
    (doc,) = chunk_elements(els)
    assert doc.page_content == "Chapter 1\nIntro\nBody"
    assert doc.metadata["section_title"] == "Chapter 1 / Intro"


def test_trailing_title_becomes_title_only_chunk():
    els = [Element("narrative", "Body", 1, SRC), Element("title", "Appendix", 2, SRC)]
    docs = chunk_elements(els)
    assert [(d.page_content, d.metadata["element_type"], d.metadata["page"]) for d in docs] == [
        ("Body", "narrative", 1),
        ("Appendix", "title", 2),
    ]
    assert docs[1].metadata["section_title"] == "Appendix"


def test_title_followed_by_table_is_not_emitted_twice():
    els = [Element("title", "Data", 1, SRC), Element("table", "a | b\n1 | 2", 1, SRC)]
    docs = chunk_elements(els)
    assert [d.metadata["element_type"] for d in docs] == ["table"]


def test_cli_element_type_choices_match_what_chunking_emits():
    import main
    from minirag.chunking import CHUNK_ELEMENT_TYPES

    action = next(a for a in main.build_parser()._actions if a.dest == "element_type")
    assert tuple(action.choices) == CHUNK_ELEMENT_TYPES
    docs = chunk_elements([
        Element("title", "T", 1, SRC), Element("narrative", "n", 1, SRC),
        Element("list", "- l", 2, SRC), Element("table", "h | v\n1 | 2", 3, SRC),
        Element("title", "Trailing", 4, SRC),
    ])
    assert {d.metadata["element_type"] for d in docs} == set(CHUNK_ELEMENT_TYPES)


def test_oversized_single_table_row_is_split():
    long_row = "cell " * 200
    docs = chunk_elements([Element("table", "name | val\n" + long_row, 1, SRC)], chunk_size=200)
    assert len(docs) > 1
    assert all(len(d.page_content) <= 200 for d in docs)
    assert all(d.page_content.startswith("name | val") for d in docs)
    assert " ".join(d.page_content.split("\n", 1)[1] for d in docs).split() == long_row.split()


UNSTRUCTURED_TABLE_HTML = (
    "<table><thead><tr><th>Name</th><th>Qty</th></tr></thead>"
    "<tbody><tr><td>Apple</td><td>3</td></tr><tr><td>Pear <b>green</b></td><td>12</td></tr></tbody></table>"
)
BARE_HEADER_HTML = (  # hi_res table output has <th> directly inside <thead>
    "<table><thead><th>Name</th><th>Qty</th></thead><tbody><tr><td>Fig</td><td>7</td></tr></tbody></table>"
)


def test_table_html_becomes_pipe_joined_rows():
    from minirag.elements import table_text_from_html

    assert table_text_from_html(UNSTRUCTURED_TABLE_HTML) == "Name | Qty\nApple | 3\nPear green | 12"
    assert table_text_from_html(BARE_HEADER_HTML) == "Name | Qty\nFig | 7"
    assert table_text_from_html("<p>no table</p>") == ""


def test_unstructured_table_is_chunked_row_by_row_with_header():
    from unstructured.documents.elements import ElementMetadata, Table
    from minirag.elements import from_unstructured

    flat = "Name Qty Apple 3 Pear green 12"  # what Table.text looks like: flattened
    raw = [Table(flat, metadata=ElementMetadata(page_number=5, text_as_html=UNSTRUCTURED_TABLE_HTML))]
    (el,) = from_unstructured(raw, SRC)
    assert el.kind == "table" and el.page == 5 and el.table_html == UNSTRUCTURED_TABLE_HTML
    assert el.text == "Name | Qty\nApple | 3\nPear green | 12"
    docs = chunk_elements([el], chunk_size=30, chunk_overlap=0)
    assert len(docs) > 1 and all(d.page_content.startswith("Name | Qty") for d in docs)
    assert all(d.metadata["table_html"] == UNSTRUCTURED_TABLE_HTML for d in docs)


def test_table_without_html_keeps_its_text():
    from unstructured.documents.elements import ElementMetadata, Table
    from minirag.elements import from_unstructured

    (el,) = from_unstructured([Table("a b c", metadata=ElementMetadata(page_number=1))], SRC)
    assert (el.kind, el.text, el.table_html) == ("table", "a b c", None)


def test_unstructured_category_mapping_and_dropped_running_text():
    from unstructured.documents import elements as u
    from minirag.elements import from_unstructured

    def md():
        return u.ElementMetadata(page_number=2)

    raw = [
        u.Title("T", metadata=md()),
        u.NarrativeText("N", metadata=md()),
        u.ListItem("L", metadata=md()),
        u.Text("X", metadata=md()),
        u.FigureCaption("C", metadata=md()),  # unknown category: kept as narrative
        u.Header("running header", metadata=md()),
        u.Footer("running footer", metadata=md()),
        u.PageNumber("12", metadata=md()),
        u.NarrativeText("   ", metadata=md()),  # blank
    ]
    out = from_unstructured(raw, SRC)
    assert [(e.kind, e.text) for e in out] == [
        ("title", "T"), ("narrative", "N"), ("list", "L"),
        ("narrative", "X"), ("narrative", "C"),
    ]
    assert all(e.page == 2 and e.source == SRC for e in out)


def test_langchain_document_input_and_missing_page_number():
    from langchain_core.documents import Document
    from minirag.elements import from_unstructured

    raw = [
        Document(page_content="Head", metadata={"category": "Title", "page_number": 3}),
        Document(page_content="no page", metadata={"category": "NarrativeText"}),
        Document(page_content="foot", metadata={"category": "Footer", "page_number": 3}),
        Document(page_content="loose", metadata={"category": "UncategorizedText", "page_number": 4}),
    ]
    out = from_unstructured(raw, SRC)
    assert [(e.kind, e.page) for e in out] == [("title", 3), ("narrative", None), ("narrative", 4)]
    assert [d.metadata["page"] for d in chunk_elements(out)] == [None, 4]


def test_metadata_filters_work_in_in_memory_qdrant():
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_qdrant import QdrantVectorStore

    els = [
        Element("narrative", "alpha prose", 1, "a.pdf"),
        Element("narrative", "beta prose", 2, "a.pdf"),
        Element("list", "- gamma item", 2, "a.pdf"),
        Element("table", "h | v\n1 | 2", 3, "a.pdf"),
        Element("narrative", "delta prose", 1, "b.pdf"),
        Element("narrative", "no page", None, "b.pdf"),
    ]
    store = QdrantVectorStore.from_documents(
        chunk_elements(els), DeterministicFakeEmbedding(size=16),
        location=":memory:", collection_name="filters",
    )

    def found(**kw):
        return [d.metadata for d in search(store, "prose", k=20, **kw)]

    assert len(found()) == 6
    assert [m["source"] for m in found(source="b.pdf")] == ["b.pdf"] * 2
    assert [m["element_type"] for m in found(element_type="table")] == ["table"]
    assert {m["element_type"] for m in found(element_type="list")} == {"list"}
    assert [m["page"] for m in found(page=2)] == [2, 2]
    assert [(m["source"], m["page"]) for m in found(source="a.pdf", page=1)] == [("a.pdf", 1)]


def test_find_pdfs_errors_clearly_when_empty(tmp_path):
    import pytest
    from ingestion import find_pdfs

    with pytest.raises(FileNotFoundError, match="No PDF files found"):
        find_pdfs(str(tmp_path))
    (tmp_path / "b.pdf").write_bytes(b"")
    (tmp_path / "a.pdf").write_bytes(b"")
    assert [p[-5:] for p in find_pdfs(str(tmp_path))] == ["a.pdf", "b.pdf"]
