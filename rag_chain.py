"""
rag_chain.py
------------
Sets up the Groq LLM and builds the RAG chain using modern LangChain LCEL.
Replaces the deprecated RetrievalQA with a clean pipeline using RunnablePassthrough.
"""

import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# ── Prompt Template ──────────────────────────────────────────────────────────

RAG_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based on the provided context.

Use ONLY the context below to answer the question. If the answer is not found in the context,
say "I don't have enough information in the provided documents to answer this question."

Context:
---------
{context}
---------

Question: {question}

Answer:"""


def get_groq_llm(
    model_name: str = "llama-3.3-70b-versatile",
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> ChatGroq:
    """
    Initializes and returns the Groq LLM client.

    Args:
        model_name (str): Groq model to use.
                          Options: "llama3-8b-8192", "llama3-70b-8192",
                                   "mixtral-8x7b-32768", "gemma2-9b-it"
        temperature (float): Sampling temperature (0 = deterministic). Default: 0.2.
        max_tokens (int): Maximum tokens in the LLM response. Default: 1024.

    Returns:
        ChatGroq: Configured Groq LLM instance.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY environment variable is not set.\n"
            "Get your free API key from: https://console.groq.com/"
        )

    print(f"[LLM] Initializing Groq LLM → Model: '{model_name}'")

    llm = ChatGroq(
        api_key=api_key,
        model_name=model_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    print(f"[LLM] Groq LLM ready.\n")
    return llm


def _format_docs(docs: list) -> str:
    """Concatenates retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(retriever, llm):
    """
    Builds the RAG chain using modern LangChain LCEL (pipe syntax).

    Pipeline:
        question → retriever → format docs → prompt → LLM → string output

    Args:
        retriever: A LangChain VectorStoreRetriever instance.
        llm: A LangChain-compatible LLM instance (e.g., ChatGroq).

    Returns:
        A tuple of (rag_chain, retriever) so sources can be fetched separately.
    """
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    # LCEL chain: pass question through retriever + format, then into prompt + LLM
    rag_chain = (
        {
            "context": retriever | _format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print("[RAG Chain] LCEL chain built successfully.\n")
    return rag_chain, retriever


def query_rag(chain_tuple, question: str) -> dict:
    """
    Runs a query through the RAG chain and returns the answer with sources.

    Args:
        chain_tuple: Tuple of (rag_chain, retriever) returned by build_rag_chain.
        question (str): The user's question.

    Returns:
        dict: {
            "answer": str,
            "sources": list of dicts with file name and page number
        }
    """
    rag_chain, retriever = chain_tuple

    # Get answer from chain
    answer = rag_chain.invoke(question)

    # Separately fetch source documents for attribution
    source_docs = retriever.invoke(question)

    # Deduplicate and format sources
    sources = []
    seen = set()
    for doc in source_docs:
        meta = doc.metadata
        source = meta.get("source", "Unknown")
        page = meta.get("page", "?")
        key = f"{source}::{page}"
        if key not in seen:
            seen.add(key)
            page_num = (page + 1) if isinstance(page, int) else page
            sources.append({"file": os.path.basename(source), "page": page_num})

    return {"answer": answer, "sources": sources}