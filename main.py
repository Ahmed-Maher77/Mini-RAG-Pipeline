from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from minirag.chunking import CHUNK_ELEMENT_TYPES
from minirag.retrieval import search
import argparse

load_dotenv()


# Get user query
def getUserQuery():
    user_query = input("Enter your query: ")
    return user_query


# Retrieve the most relevant chunks to the user query from Qdrant db
def retrieveChunks(user_query, source=None, element_type=None, page=None):
    # embed the user query - convert into vector embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    # Connect to the existing Qdrant collection
    vector_store = QdrantVectorStore.from_existing_collection(
        collection_name="ai_art",
        embedding=embeddings,
        url="http://localhost:6333",
    )

    # Retrieve the most relevant chunks
    relevant_chunks = search(
        vector_store, user_query, k=3, source=source, element_type=element_type, page=page
    )
    return "\n\n".join([doc.page_content for doc in relevant_chunks])



def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", help="only chunks from this file name")
    parser.add_argument(
        "--element-type",
        choices=CHUNK_ELEMENT_TYPES,
        help="only chunks of this type ('title' = heading-only chunks, which are rare)",
    )
    parser.add_argument("--page", type=int, help="only chunks from this page")
    return parser


def main():
    args = build_parser().parse_args()

    # Get user query + retrieve the most relevant chunks
    user_question = getUserQuery()
    relevant_chunks = retrieveChunks(user_question, args.source, args.element_type, args.page)

    # build a prompt template
    template_str = """You are a helpful AI assistant that answers the user question only based on the following context:
    {context}
    Question: {question}
    Then give the user a direct answer to the question based on the context. If the answer is not contained within the context, say "I don't know" and do not make up an answer."""
    prompt_template = PromptTemplate.from_template(template_str)

    # Initialize the LLM
    llm = ChatOllama(
        model="gpt-oss:120b-cloud"
    )

    # Build and Invoke the chain
    chain = prompt_template | llm
    response = chain.invoke({
        "context": relevant_chunks,
        "question": user_question
    })

    print(f"Answer: {response.content}")


if __name__ == "__main__":
    main()
