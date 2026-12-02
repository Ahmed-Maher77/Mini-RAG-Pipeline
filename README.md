# Mini-RAG

A minimal Retrieval-Augmented Generation (RAG) pipeline built with LangChain, Qdrant, and HuggingFace embeddings. Ingest PDF documents into a vector store and query them using an LLM with grounded, context-aware responses.

## Overview

Mini-RAG demonstrates the core concepts of RAG systems:

1. **Ingestion** — Parse every PDF in `data/` with Unstructured (local partitioner, or the hosted API when a key is set) into typed elements, chunk them element-aware, generate embeddings, and store them in Qdrant.
2. **Retrieval & Generation** — Embed a user query, retrieve the top-k most relevant chunks from the vector store, and pass them as context to an LLM for answer generation.

## Prerequisites

- Python 3.12+
- [Qdrant](https://qdrant.tech/documentation/quickstart/) running locally on port 6333
- [Ollama](https://ollama.com/) running locally with a compatible model
- Tesseract OCR (optional; falls back to RapidOCR automatically if Tesseract is not installed)

## Installation

```bash
# Clone the repository
git clone https://github.com/Ahmed-Maher77/Mini-RAG-Pipeline.git
cd Mini-RAG-Pipeline

# Create and activate a virtual environment
# Install dependencies (creates .venv)
uv sync
```

## Configuration

An Unstructured API key is optional. Without it, ingestion uses Unstructured's local PDF partitioner. If using the hosted API, create a `.env` file in the project root:

```
UNSTRUCTURED_API_KEY=your_unstructured_api_key
```

## Usage

### 1. Start Infrastructure

Start Qdrant and Ollama in separate terminals:

```bash
# Qdrant (Docker)
docker run -p 6333:6333 qdrant/qdrant

# Ollama — pull a model first if needed
ollama pull gpt-oss:120b-cloud
```

### 2. Ingest Data

Place your PDF files in the `data/` directory, then run:

```bash
uv run python ingestion.py
```

This will:
- Parse every PDF in `data/` into typed elements (title, narrative, list, table)
- Group the elements into chunks of up to 1000 characters with 200-character overlap
- Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- Store the vectors in a Qdrant collection named `ai_art`

### 3. Query

```bash
uv run python main.py
```

Enter a natural language question at the prompt. The system will retrieve the 3 most relevant document chunks and generate a grounded answer using the configured LLM.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌────────────────┐
│  PDF Loader  │────▶│ Text Splitter│────▶│   Embeddings   │
│(Unstructured)│     │ (by element) │     │ (MiniLM-L6-v2) │
└──────────────┘     └──────────────┘     └───────┬────────┘
                                                   │
                                                   ▼
                                         ┌────────────────┐
                                         │ Qdrant Vector  │
                                         │     Store      │
                                         └───────┬────────┘
                                                   │
                      ┌──────────────┐     ┌──────▼─────────┐
                      │   LLM via    │◀────│  Retriever     │
                      │   Ollama     │     │ (similarity)   │
                      └──────┬───────┘     └───────▲────────┘
                             │                     │
                             ▼                     │
                      ┌──────────────┐     ┌───────┴────────┐
                      │   Answer     │     │  User Query    │
                      └──────────────┘     └────────────────┘
```

## Tech Stack

| Component        | Technology                                 |
|------------------|--------------------------------------------|
| Framework        | [LangChain](https://www.langchain.com/)    |
| Embeddings       | [HuggingFace](https://huggingface.co/) — `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database  | [Qdrant](https://qdrant.tech/)             |
| LLM Runtime      | [Ollama](https://ollama.com/)              |
| PDF Parsing      | [Unstructured](https://unstructured.io/)   |
| Package Manager  | [uv](https://docs.astral.sh/uv/)           |

## Project Structure

```
Mini-RAG-Pipeline/
├── data/                  # Source documents (PDFs)
├── minirag/               # Element parsing, element-aware chunking, retrieval helpers
├── scripts/               # Parser comparison and retrieval evaluation
├── eval/                  # Labeled evaluation queries and labeling method
├── reports/               # Generated parser and retrieval reports
├── tests/                 # pytest suite
├── docs/                  # Evidence map
├── ingestion.py           # Ingestion pipeline
├── main.py                # Query interface and RAG chain
├── pyproject.toml         # Project dependencies
└── .env                   # Environment variables (git-ignored, optional)
```

## Element-aware ingestion

PDF ingestion preserves title, narrative, list, and table elements with source and page metadata. `uv run python ingestion.py` ingests every `*.pdf` in `data/` and stops with a clear error if there are none. Pages without a usable text layer are OCRed with Tesseract when available, falling back automatically to RapidOCR (`rapidocr-onnxruntime`).

Details of the element handling:

- Running headers, footers and page numbers (Unstructured `Header`, `Footer`, `PageNumber`) are dropped. Unknown categories (for example `FigureCaption`) are kept as narrative text. A missing page number is stored as `null`, not guessed.
- Consecutive headings are kept together in the next chunk and in its `section_title` (`Chapter 1 / Intro`). A heading with nothing after it becomes a title-only chunk.
- Tables: Unstructured flattens `Table.text`, so rows are rebuilt from `metadata.text_as_html` (one row per line, cells joined with ` | `, header first). Oversized tables are split row by row with the header repeated, and a single row longer than the chunk size is split too. The sample PDF in `data/` contains no tables (Unstructured and pdfplumber both find none), so table handling is demonstrated with test fixtures, not with the sample PDF.

Query-time filters: `uv run python main.py --source AI-Art-Joanna-Zylinska.pdf --element-type narrative --page <page-number>` (each filter is optional). `--element-type` accepts `narrative`, `list`, `table` and `title`; `title` only matches title-only chunks (a heading with no text after it), so it is rarely useful.

## Evaluation and tests

- `uv run python scripts/compare_parsers.py` compares Unstructured, PyMuPDF, and pdfplumber on the PDFs in `data/` and regenerates [`reports/parser-comparison.md`](reports/parser-comparison.md).
- `uv run python scripts/evaluate.py` measures retrieval MRR and Recall@k and regenerates [`reports/retrieval-eval.md`](reports/retrieval-eval.md) and [`reports/chunk-tuning.md`](reports/chunk-tuning.md). The labeling method is in [`eval/README.md`](eval/README.md).
- `uv run pytest` runs the test suite.

The [evidence map](docs/skills-evidence.md) links each capability to its code, tests and reports.

## License

Released under the [MIT License](LICENSE).
