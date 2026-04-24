"""
embedder.py
-----------
Initializes the embedding model used to convert text chunks
into dense vector representations.
Uses HuggingFace sentence-transformers (runs locally, no API key needed).
"""

from langchain_huggingface import HuggingFaceEmbeddings


def get_embedding_model(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> HuggingFaceEmbeddings:
    """
    Loads and returns a HuggingFace embedding model.

    Args:
        model_name (str): HuggingFace model name/path.
                          Default: 'all-MiniLM-L6-v2' (fast, lightweight, 384-dim).

    Returns:
        HuggingFaceEmbeddings: LangChain-compatible embedding model instance.

    Popular alternatives:
        - "sentence-transformers/all-mpnet-base-v2"  (better quality, 768-dim)
        - "BAAI/bge-small-en-v1.5"                   (strong retrieval model)
        - "BAAI/bge-large-en-v1.5"                   (best quality, larger)
    """
    print(f"[Embedder] Loading embedding model: '{model_name}'")

    embedding_model = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},       # Change to "cuda" if GPU is available
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"[Embedder] Embedding model loaded successfully.\n")
    return embedding_model