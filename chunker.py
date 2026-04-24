"""
chunker.py
----------
Splits loaded documents into smaller, overlapping chunks
for better embedding and retrieval accuracy.
"""

# NEW — correct package
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list:
    """
    Splits documents into overlapping chunks using RecursiveCharacterTextSplitter.

    Args:
        documents (list): List of LangChain Document objects.
        chunk_size (int): Maximum number of characters per chunk. Default: 1000.
        chunk_overlap (int): Number of overlapping characters between chunks. Default: 200.

    Returns:
        list: A list of chunked LangChain Document objects.
    """
    print(f"[Chunker] Splitting {len(documents)} page(s) into chunks...")
    print(f"  → Chunk size: {chunk_size} | Overlap: {chunk_overlap}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)
    print(f"[Chunker] Total chunks created: {len(chunks)}\n")
    return chunks