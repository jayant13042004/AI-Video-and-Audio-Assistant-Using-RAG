
import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embeddings():
    try:
        return HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"}
        )

    except Exception as e:
        raise RuntimeError(f"Failed to load embedding model: {e}") from e


def build_vector_store(transcript: str) -> Chroma:

    if not transcript or not transcript.strip():
        raise ValueError("Transcript cannot be empty.")

    try:
        print("Building vector store...")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_text(transcript)

        if not chunks:
            raise ValueError("No chunks were generated from the transcript.")

        docs = [
            Document(
                page_content=chunk,
                metadata={"chunk_index": i}
            )
            for i, chunk in enumerate(chunks)
        ]

        embeddings = get_embeddings()

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR
        )

        # Remove existing records before rebuilding the collection
        existing_data = vector_store.get()

        if existing_data["ids"]:
            vector_store.delete(ids=existing_data["ids"])

        vector_store.add_documents(docs)

        print(f"Vector store built successfully with {len(docs)} chunks.")

        return vector_store

    except Exception as e:
        raise RuntimeError(f"Failed to build vector store: {e}") from e


def load_vector_store() -> Chroma:

    try:
        embeddings = get_embeddings()

        vector_store = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=CHROMA_DIR
        )

        if vector_store._collection.count() == 0:
            raise ValueError("Vector store is empty or does not exist.")

        return vector_store

    except Exception as e:
        raise RuntimeError(f"Failed to load vector store: {e}") from e


def get_retriever(vector_store: Chroma, k: int = 4):

    if not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    try:
        return vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )

    except Exception as e:
        raise RuntimeError(f"Failed to create retriever: {e}") from e
