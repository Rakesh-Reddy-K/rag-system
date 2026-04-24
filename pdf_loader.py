"""
pdf_loader.py
-------------
Loads all PDF documents from a given folder path.
Returns a list of LangChain Document objects.
"""

import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_pdfs_from_folder(folder_path: str) -> list:
    """
    Recursively loads all PDF files from the given folder.

    Args:
        folder_path (str): Path to the folder containing PDF files.

    Returns:
        list: A list of LangChain Document objects loaded from all PDFs.
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    pdf_files = list(folder.rglob("*.pdf"))
    if not pdf_files:
        raise ValueError(f"No PDF files found in: {folder_path}")

    print(f"[PDF Loader] Found {len(pdf_files)} PDF file(s) in '{folder_path}'")

    all_documents = []
    for pdf_path in pdf_files:
        print(f"  → Loading: {pdf_path.name}")
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        all_documents.extend(docs)

    print(f"[PDF Loader] Total pages loaded: {len(all_documents)}\n")
    return all_documents