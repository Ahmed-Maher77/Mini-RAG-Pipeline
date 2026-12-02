"""Element-aware chunking: keeps element types, page, source and table structure."""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .elements import Element


# element_type values that chunk_elements can emit (also the CLI --element-type choices).
# "title" only appears on a title-only chunk: a heading with no prose or table after it.
CHUNK_ELEMENT_TYPES = ("narrative", "list", "table", "title")


def _doc(text: str, el_kinds: str, page: int | None, source: str, **extra) -> Document:
    return Document(
        page_content=text,
        metadata={"source": source, "element_type": el_kinds, "page": page, **extra},
    )


def chunk_elements(
    elements: list[Element], chunk_size: int = 1000, chunk_overlap: int = 200
) -> list[Document]:
    """Chunk without merging everything into one block.

    - A title starts a new section: it is written at the top of the section's first chunk
      and stored as section_title metadata on every chunk of the section. Consecutive
      titles (e.g. "Chapter 1" then "Intro") are kept together: newline-joined in the
      chunk text and " / "-joined in section_title. Following narrative/list elements of
      the same page are packed together up to chunk_size.
    - A heading that is followed by nothing (end of input) becomes a title-only chunk
      with element_type "title", so it is not lost.
    - Tables are never merged with prose. A table that fits stays whole (HTML kept in
      metadata); an oversized one is split row by row, repeating the header row.
    - A chunk's element_type is one of CHUNK_ELEMENT_TYPES.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len
    )
    docs: list[Document] = []
    buf: list[Element] = []
    pending: list[Element] = []  # section titles not yet written into a chunk
    section = ""
    section_start = 0  # len(docs) when the current section's first title was seen

    def flush() -> None:
        nonlocal buf, pending
        if not buf:
            return
        kind = buf[0].kind if len({e.kind for e in buf}) == 1 else "narrative"
        text = "\n".join(e.text for e in buf)
        if pending:
            text = "\n".join([*(t.text for t in pending), text])
            pending = []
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
            if pending and len(docs) > section_start:
                pending = []  # earlier titles already reached a chunk (a table) via metadata
            if not pending:
                section, section_start = el.text, len(docs)
            else:
                section = f"{section} / {el.text}"
            pending.append(el)
            continue
        if buf and (el.page != buf[0].page or el.kind != buf[0].kind):
            flush()
        elif buf and sum(len(e.text) + 1 for e in buf) + len(el.text) > chunk_size:
            flush()
        buf.append(el)
    flush()
    if pending and len(docs) == section_start:
        text = "\n".join(t.text for t in pending)
        for piece in splitter.split_text(text):
            docs.append(_doc(piece, "title", pending[0].page, pending[0].source, section_title=section))
    return docs


def _table_chunks(el: Element, chunk_size: int, section: str) -> list[Document]:
    meta = {"section_title": section}
    if el.table_html:
        meta["table_html"] = el.table_html
    if len(el.text) <= chunk_size:
        return [_doc(el.text, "table", el.page, el.source, **meta)]
    lines = el.text.splitlines()
    # Repeat the header row in every chunk unless it is too long to leave room for data.
    header = [lines[0]] if len(lines[0]) <= chunk_size // 2 else []
    rows: list[str] = []
    room = chunk_size - sum(len(h) + 1 for h in header)
    for line in lines[len(header):]:
        if len(line) > room:  # a single row longer than a chunk: split it by characters
            row_splitter = RecursiveCharacterTextSplitter(
                chunk_size=room, chunk_overlap=0, length_function=len
            )
            rows.extend(row_splitter.split_text(line))
        else:
            rows.append(line)
    out: list[Document] = []
    cur: list[str] = []
    for row in rows:
        if cur and sum(len(x) + 1 for x in [*header, *cur]) + len(row) > chunk_size:
            out.append(_doc("\n".join([*header, *cur]), "table", el.page, el.source, **meta))
            cur = []
        cur.append(row)
    if cur or not out:
        out.append(_doc("\n".join([*header, *cur]), "table", el.page, el.source, **meta))
    return out
