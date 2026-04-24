"""
app.py
------
Main entry point for the RAG pipeline.

Usage:
    python app.py --index --pdf_folder ./pdfs        # Index PDFs into ChromaDB
    python app.py --query "Your question here"       # Query the indexed store
    python app.py --interactive                      # Start interactive Q&A session
"""

import os
import sys
import argparse

from pdf_loader import load_pdfs_from_folder
from chunker import chunk_documents
from embedder import get_embedding_model
from vector_store import build_vector_store, load_vector_store, get_retriever
from rag_chain import get_groq_llm, build_rag_chain, query_rag
from dotenv import load_dotenv
load_dotenv()


# ── Configuration ─────────────────────────────────────────────────────────────

PDF_FOLDER       = "./data"          # Default folder containing PDF files
CHROMA_DIR       = "./chroma_db"     # ChromaDB persistence directory
CHUNK_SIZE       = 1000              # Characters per chunk
CHUNK_OVERLAP    = 200               # Overlap between chunks
TOP_K            = 5                 # Number of chunks to retrieve per query
GROQ_MODEL       = "llama-3.3-70b-versatile" # Groq model to use
EMBED_MODEL      = "sentence-transformers/all-MiniLM-L6-v2"


# ── Pipeline Steps ────────────────────────────────────────────────────────────

def run_indexing(pdf_folder: str):
    """
    Full indexing pipeline:
      1. Load PDFs → 2. Chunk → 3. Embed → 4. Store in ChromaDB
    """
    print("=" * 60)
    print("   RAG INDEXING PIPELINE")
    print("=" * 60)

    # Step 1: Load PDFs
    documents = load_pdfs_from_folder(pdf_folder)

    # Step 2: Chunk documents
    chunks = chunk_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    # Step 3: Load embedding model
    embedding_model = get_embedding_model(EMBED_MODEL)

    # Step 4: Build and persist ChromaDB
    build_vector_store(chunks, embedding_model, persist_dir=CHROMA_DIR)

    print("=" * 60)
    print("✅ Indexing complete! You can now query with --query or --interactive.")
    print("=" * 60)


def run_query(question: str) -> str:
    """
    Query pipeline:
      1. Load embeddings → 2. Load ChromaDB → 3. Retrieve → 4. Generate answer
    """
    # Load embedding model
    embedding_model = get_embedding_model(EMBED_MODEL)

    # Load existing vector store
    vector_store = load_vector_store(embedding_model, persist_dir=CHROMA_DIR)

    # Get retriever
    retriever = get_retriever(vector_store, top_k=TOP_K)

    # Initialize Groq LLM
    llm = get_groq_llm(model_name=GROQ_MODEL)

    # Build RAG chain
    chain = build_rag_chain(retriever, llm)

    # Run query
    print(f"\n🔍 Question: {question}\n")
    result = query_rag(chain, question)

    print("─" * 60)
    print(f"💬 Answer:\n{result['answer']}")
    print("─" * 60)

    if result["sources"]:
        print("📄 Sources:")
        for src in result["sources"]:
            print(f"   • {src['file']}  (Page {src['page']})")
    print("─" * 60)

    return result["answer"]


def run_interactive():
    """
    Starts an interactive Q&A session in the terminal.
    Type 'exit' or 'quit' to stop.
    """
    print("=" * 60)
    print("   RAG INTERACTIVE Q&A SESSION")
    print("   Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    # Pre-load all components once
    embedding_model = get_embedding_model(EMBED_MODEL)
    vector_store    = load_vector_store(embedding_model, persist_dir=CHROMA_DIR)
    retriever       = get_retriever(vector_store, top_k=TOP_K)
    llm             = get_groq_llm(model_name=GROQ_MODEL)
    chain           = build_rag_chain(retriever, llm)

    print("\nComponents loaded. Ready for questions!\n")

    while True:
        try:
            question = input("❓ You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        result = query_rag(chain, question)

        print("─" * 60)
        print(f"💬 Answer:\n{result['answer']}")
        print("─" * 60)

        if result["sources"]:
            print("📄 Sources:")
            for src in result["sources"]:
                print(f"   • {src['file']}  (Page {src['page']})")
        print()


# ── CLI Entry Point ───────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="RAG System — PDF Indexing & Querying with ChromaDB + Groq",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument(
        "--index",
        action="store_true",
        help="Run the indexing pipeline (load PDFs → chunk → embed → store in ChromaDB)",
    )
    parser.add_argument(
        "--pdf_folder",
        type=str,
        default=PDF_FOLDER,
        help=f"Path to folder containing PDF files (default: '{PDF_FOLDER}')",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Ask a single question against the indexed documents",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start an interactive multi-turn Q&A session",
    )

    args = parser.parse_args()

    # Validate: at least one mode must be selected
    if not args.index and not args.query and not args.interactive:
        parser.print_help()
        print("\nError: Please specify --index, --query, or --interactive.")
        sys.exit(1)

    # Run indexing if requested
    if args.index:
        run_indexing(args.pdf_folder)

    # Run single query
    if args.query:
        run_query(args.query)

    # Run interactive session
    if args.interactive:
        run_interactive()


if __name__ == "__main__":
    main()