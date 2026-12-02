"""Element-aware chunking: keeps element types, page, source and table structure."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .elements import Element


def _doc(text: str, el_kinds: str, page: int, source: str, **extra) -> Document:
    return Document(
        page_content=text,
        metadata={"source": source, "element_type": el_kinds, "page": page, **extra},
    )


def chunk_elements(
    elements: list[Element], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Chunk without merging everything into one block.

    - A title starts a new section: it is written at the top of the section's first chunk
      and stored as section_title metadata on every chunk of the section. Following
      narrative/list elements of the same page are packed together up to chunk_size.
    - Tables are never merged with prose. A table that fits stays whole (HTML kept in
      metadata); an oversized one is split row by row, repeating the header row.
    - A chunk's element_type is the type of its content (narrative/list/table/title).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    docs: list[Document] = []
    buf: list[Element] = []
    section = ""
    heading_pending = False  # section title not yet written into a chunk

    def flush() -> None:
        nonlocal buf, heading_pending
        if not buf:
            return
        kind = buf[0].kind if len({e.kind for e in buf}) == 1 else "narrative"
        text = "\n".join(e.text for e in buf)
        if heading_pending:
            text = f"{section}\n{text}"
            heading_pending = False
        for piece in splitter.split_text(text):
            docs.append(_doc(piece, kind, buf[0].page, buf[0].source, section_title=section))
        buf = []

    for el in elements:
        if el.kind == "table":
            flush()
            docs.extend(_table_chunks(el, chunk_size, section))
            continue
        if el.kind == "title":
            flush()
            section, heading_pending = el.text, True
            continue
        elif buf and (el.page != buf[0].page or el.kind != buf[0].kind):
            flush()
        elif buf and sum(len(e.text) + 1 for e in buf) + len(el.text) > chunk_size:
            flush()
        buf.append(el)
    flush()
    return docs


def _table_chunks(el: Element, chunk_size: int, section: str) -> list[Document]:
    meta = {"section_title": section}
    if el.table_html:
        meta["table_html"] = el.table_html
    if len(el.text) <= chunk_size:
        return [_doc(el.text, "table", el.page, el.source, **meta)]
    lines = el.text.splitlines()
    header, rows = lines[0], lines[1:]
    out: list[Document] = []
    cur: list[str] = []
    for row in rows or [""]:
        if cur and len(header) + sum(len(r) + 1 for r in cur) + len(row) > chunk_size:
            out.append(_doc("\n".join([header, *cur]), "table", el.page, el.source, **meta))
            cur = []
        cur.append(row)
    out.append(_doc("\n".join([header, *cur]), "table", el.page, el.source, **meta))
    return out
