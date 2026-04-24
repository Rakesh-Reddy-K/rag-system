"""
vector_store.py
---------------
Handles storing and retrieving document chunks using ChromaDB.
Supports both creating a new store and loading an existing one.
"""

import os
from langchain_chroma import Chroma


CHROMA_PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "rag_documents"


def build_vector_store(chunks: list, embedding_model, persist_dir: str = CHROMA_PERSIST_DIR) -> Chroma:
    """
    Creates a new ChromaDB vector store from document chunks.
    If a store already exists at persist_dir, it will be overwritten.

    Args:
        chunks (list): List of chunked LangChain Document objects.
        embedding_model: A LangChain-compatible embedding model instance.
        persist_dir (str): Directory where ChromaDB data will be persisted.

    Returns:
        Chroma: A LangChain Chroma vector store instance.
    """
    print(f"[VectorStore] Building ChromaDB from {len(chunks)} chunks...")
    print(f"  → Persisting to: '{persist_dir}'")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_dir,
    )

    print(f"[VectorStore] ChromaDB built and persisted successfully.\n")
    return vector_store


def load_vector_store(embedding_model, persist_dir: str = CHROMA_PERSIST_DIR) -> Chroma:
    """
    Loads an existing ChromaDB vector store from disk.

    Args:
        embedding_model: A LangChain-compatible embedding model instance.
        persist_dir (str): Directory where ChromaDB data was previously saved.

    Returns:
        Chroma: A LangChain Chroma vector store instance.

    Raises:
        FileNotFoundError: If the persist directory does not exist.
    """
    if not os.path.exists(persist_dir):
        raise FileNotFoundError(
            f"No ChromaDB found at '{persist_dir}'. "
            "Run the indexing pipeline first to build the vector store."
        )

    print(f"[VectorStore] Loading existing ChromaDB from '{persist_dir}'...")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=persist_dir,
    )

    count = vector_store._collection.count()
    print(f"[VectorStore] Loaded ChromaDB with {count} stored vectors.\n")
    return vector_store


def get_retriever(vector_store: Chroma, top_k: int = 5):
    """
    Returns a retriever from the vector store for similarity search.

    Args:
        vector_store (Chroma): A Chroma vector store instance.
        top_k (int): Number of top relevant chunks to retrieve. Default: 5.

    Returns:
        VectorStoreRetriever: LangChain retriever instance.
    """
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )