# Task 06 part A evidence

| Part ID | Implementation and evidence | Verification command |
|---|---|---|
| S15-P1 | `scripts/compare_parsers.py` compares Unstructured, PyMuPDF, and pdfplumber on `data/AI-Art-Joanna-Zylinska.pdf`; generated timings, parser counts, and excerpts flagged from old character-based chunks are in `reports/parser-comparison.md`. | `uv run python scripts/compare_parsers.py` |
| S15-P2 | `minirag/elements.py` maps PDF elements to title/narrative/list/table, detects pages without a text layer, and applies Tesseract OCR with automatic RapidOCR (`rapidocr-onnxruntime`) fallback; `minirag/chunking.py` retains type, page, source, section title, and table HTML while keeping table rows together. The sample PDF contains no tables, so table handling (rows rebuilt from Unstructured's `text_as_html`, header-repeating splits) is proven with fixtures in `tests/test_minirag.py`, which also covers type separation, consecutive/trailing titles, category mapping, dropped headers/footers, metadata and filters against in-memory Qdrant, OCR detection/fallback, and PIL-rendered image recovery through the RapidOCR fallback path. | `uv run pytest` |
| S14-P2 | `minirag/retrieval.py` builds source/type/page filters and computes MRR/Recall@k; `main.py` exposes query-time filters. `eval/queries.json` contains labeled queries from the repository PDF; `eval/README.md` documents passage sampling, gold passage selection, query authoring, and relevance judgments. `scripts/evaluate.py` regenerates `reports/retrieval-eval.md` and `reports/chunk-tuning.md`. | `uv run python scripts/evaluate.py`; `uv run pytest` |

The parser and retrieval reports are generated artifacts. Re-run their listed commands to reproduce measurements in the current environment.
