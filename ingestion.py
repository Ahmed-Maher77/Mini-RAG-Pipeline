import glob
import os

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore

from minirag.chunking import chunk_elements
from minirag.elements import partition_pdf_file

load_dotenv()


def find_pdfs(data_dir="data"):
    pdfs = sorted(glob.glob(os.path.join(data_dir, "*.pdf")))
    if not pdfs:
        raise FileNotFoundError(
            f"No PDF files found in '{data_dir}/'. Add at least one .pdf file there and re-run."
        )
    return pdfs


def ingest_data(chunk_size=1000, chunk_overlap=200):
    # ============ partition every PDF in data/ into typed elements (OCR for pages without text) ============
    documents = []
    for pdf in find_pdfs():
        elements = partition_pdf_file(pdf)
        # ============ element-aware chunks keep type, page, source and table structure ============
        documents += chunk_elements(elements, chunk_size, chunk_overlap)

    # ============ convert data into vector embeddings ============
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # ============ store the embeddings in a vector database (Qdrant) ============
    QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection_name="ai_art",
    )

    print("Data ingestion complete. Documents have been processed and stored in the vector database.")


if __name__ == "__main__":
    ingest_data()
