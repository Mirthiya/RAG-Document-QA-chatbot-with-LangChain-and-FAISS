"""
vector_store.py
───────────────
Manages the FAISS vector store lifecycle:
  - Build from document chunks
  - Persist to disk (for session reuse)
  - Load from disk
  - Add new documents incrementally
  - Expose a configured retriever
"""

import os
from typing import List, Optional

from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import settings


# ── Embedding model (singleton — expensive to initialise) ─────────────────────
_embeddings: Optional[HuggingFaceEmbeddings] = None


def get_embeddings() -> HuggingFaceEmbeddings:
    """
    Return a cached HuggingFace embedding model.

    Uses sentence-transformers/all-MiniLM-L6-v2 by default:
    - 384-dimensional dense vectors
    - ~80 MB model size
    - No API key required
    - Competitive performance on semantic search benchmarks
    """
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def build_vectorstore(chunks: List[Document]) -> FAISS:
    """
    Build a new FAISS index from document chunks.

    Args:
        chunks: Pre-split Document objects with text and metadata.

    Returns:
        Populated FAISS vector store.
    """
    if not chunks:
        raise ValueError("Cannot build vector store from empty chunk list.")

    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def save_vectorstore(vectorstore: FAISS, name: str = "index") -> str:
    """
    Persist the FAISS index to disk.

    Args:
        vectorstore: The FAISS instance to save.
        name:        Sub-directory name inside vectorstore_dir.

    Returns:
        Absolute path to the saved index directory.
    """
    save_path = os.path.join(settings.vectorstore_dir, name)
    vectorstore.save_local(save_path)
    return save_path


def load_vectorstore(name: str = "index") -> Optional[FAISS]:
    """
    Load a persisted FAISS index from disk.

    Args:
        name: Sub-directory name inside vectorstore_dir.

    Returns:
        Loaded FAISS instance, or None if no saved index exists.
    """
    load_path = os.path.join(settings.vectorstore_dir, name)

    if not os.path.exists(load_path):
        return None

    embeddings = get_embeddings()
    return FAISS.load_local(
        load_path,
        embeddings,
        allow_dangerous_deserialization=True,  # safe — we wrote this file
    )


def add_documents(
    vectorstore: FAISS,
    new_chunks: List[Document],
    save: bool = True,
    name: str = "index",
) -> FAISS:
    """
    Incrementally add new document chunks to an existing vector store.

    Args:
        vectorstore: Existing FAISS instance.
        new_chunks:  New chunks to embed and insert.
        save:        Whether to persist after adding.
        name:        Index name to save under.

    Returns:
        Updated FAISS instance.
    """
    vectorstore.add_documents(new_chunks)
    if save:
        save_vectorstore(vectorstore, name)
    return vectorstore


def get_retriever(vectorstore: FAISS):
    """
    Return a configured LangChain retriever from the vector store.

    Uses MMR (Maximal Marginal Relevance) to balance relevance and diversity,
    reducing repetition in retrieved context chunks.

    Args:
        vectorstore: Populated FAISS instance.

    Returns:
        LangChain VectorStoreRetriever.
    """
    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": settings.retriever_top_k,
            "fetch_k": settings.retriever_top_k * 3,
            "lambda_mult": 0.7,   # 0 = max diversity, 1 = max relevance
        },
    )
