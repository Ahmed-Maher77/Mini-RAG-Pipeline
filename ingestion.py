from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_unstructured import UnstructuredLoader
from dotenv import load_dotenv
import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore



load_dotenv()


def ingest_data():
    # ============ load the data as documents ============
    # Initialize the loader
    loader = UnstructuredLoader(
        file_path="data/AI-Art-Joanna-Zylinska.pdf",
        api_key=os.getenv("UNSTRUCTURED_API_KEY"),
        partition_via_api=True,  # Tells LangChain to use the remote API engine
    )

    # Load documents into LangChain format
    docs = loader.load()


    # ============ split data in text chunks ============
    # 1. Initialize the splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )

    # 2. Split raw text into strings
    raw_text = "\n\n".join([doc.page_content for doc in docs])

    # 3. split into LangChain Document objects (small chunks of text)
    documents = text_splitter.create_documents([raw_text])


    # ============ convert data into vector embeddings ============
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ============ store the embeddings in a vector database (Qdrant) ============
    vector_store = QdrantVectorStore.from_documents(
        documents=documents,
        embedding=embeddings,
        url="http://localhost:6333",
        collection_name="ai_art",
    )

    print("Data ingestion complete. Documents have been processed and stored in the vector database.")



if __name__ == "__main__":
    ingest_data()


# vodafone