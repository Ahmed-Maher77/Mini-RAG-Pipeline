# Mini-RAG

A minimal Retrieval-Augmented Generation (RAG) pipeline built with LangChain, Qdrant, and HuggingFace embeddings. Ingest PDF documents into a vector store and query them using an LLM with grounded, context-aware responses.

## Overview

Mini-RAG demonstrates the core concepts of RAG systems:

1. **Ingestion** — Load PDFs via the Unstructured API, split into overlapping text chunks, generate embeddings, and store them in Qdrant.
2. **Retrieval & Generation** — Embed a user query, retrieve the top-k most relevant chunks from the vector store, and pass them as context to an LLM for answer generation.

## Prerequisites

- Python 3.12+
- [Qdrant](https://qdrant.tech/documentation/quickstart/) running locally on port 6333
- [Ollama](https://ollama.com/) running locally with a compatible model
- An [Unstructured](https://unstructured.io/) API key

## Installation

```bash
# Clone the repository
git clone https://github.com/Ahmed-Maher77/Mini-RAG-Pipeline.git
cd Mini-RAG-Pipeline

# Create and activate a virtual environment
uv venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# Install dependencies
uv sync
```

## Configuration

Create a `.env` file in the project root:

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
python ingestion.py
```

This will:
- Load and parse the PDF document
- Split it into chunks of 1000 characters with 200-character overlap
- Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- Store the vectors in a Qdrant collection named `ai_art`

### 3. Query

```bash
python main.py
```

Enter a natural language question at the prompt. The system will retrieve the 3 most relevant document chunks and generate a grounded answer using the configured LLM.

## Architecture

```
┌──────────────┐     ┌──────────────┐     ┌────────────────┐
│  PDF Loader  │────▶│ Text Splitter│────▶│   Embeddings   │
│ (Unstructured)│     │  (Recursive) │     │ (MiniLM-L6-v2) │
└──────────────┘     └──────────────┘     └───────┬────────┘
                                                   │
                                                   ▼
                                         ┌────────────────┐
                                         │  Qdrant Vector  │
                                         │     Store       │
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
Mini-RAG/
├── data/                  # Source documents (PDFs)
├── ingestion.py           # Data ingestion pipeline
├── main.py                # Query interface and RAG chain
├── pyproject.toml         # Project dependencies
├── .env                   # Environment variables (git-ignored)
└── README.md
```

## License

This project is released under the MIT License
