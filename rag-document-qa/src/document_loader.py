"""
document_loader.py
──────────────────
Loads documents of multiple formats (PDF, TXT, DOCX) and splits them
into overlapping chunks suitable for embedding and retrieval.
"""

import os
import tempfile
from pathlib import Path
from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    DirectoryLoader,
)

from src.config import settings


# ── Supported extensions ──────────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}


def load_single_file(file_path: str) -> List[Document]:
    """
    Load a single document from disk.

    Args:
        file_path: Absolute or relative path to the file.

    Returns:
        List of LangChain Document objects (one per page for PDFs).

    Raises:
        ValueError: If the file extension is not supported.
    """
    ext = Path(file_path).suffix.lower()

    loaders = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".md": TextLoader,
        ".docx": Docx2txtLoader,
    }

    if ext not in loaders:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )

    loader = loaders[ext](file_path)
    docs = loader.load()

    # Tag each chunk with source filename for citation
    for doc in docs:
        doc.metadata["source"] = Path(file_path).name

    return docs


def load_from_bytes(file_bytes: bytes, filename: str) -> List[Document]:
    """
    Load a document from raw bytes (e.g., Streamlit uploaded file).

    Args:
        file_bytes: Raw file content.
        filename:   Original filename (used to determine extension).

    Returns:
        List of LangChain Document objects.
    """
    ext = Path(filename).suffix.lower()
    suffix = ext if ext else ".tmp"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    try:
        docs = load_single_file(tmp_path)
        # Restore the real filename in metadata
        for doc in docs:
            doc.metadata["source"] = filename
        return docs
    finally:
        os.unlink(tmp_path)


def load_directory(directory: str) -> List[Document]:
    """
    Recursively load all supported documents from a directory.

    Args:
        directory: Path to the directory.

    Returns:
        Combined list of Document objects from all files.
    """
    all_docs: List[Document] = []

    for ext in SUPPORTED_EXTENSIONS:
        loader = DirectoryLoader(
            directory,
            glob=f"**/*{ext}",
            loader_cls=_get_loader_cls(ext),
            show_progress=True,
            use_multithreading=True,
        )
        try:
            docs = loader.load()
            all_docs.extend(docs)
        except Exception:
            # Skip directories with no matching files silently
            pass

    return all_docs


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into overlapping chunks for embedding.

    Uses RecursiveCharacterTextSplitter which tries to split on paragraph
    boundaries first, falling back to sentence and character boundaries.

    Args:
        documents: Raw loaded Document objects.

    Returns:
        List of chunked Document objects with preserved metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # Add chunk index to metadata for debugging / citation
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    return chunks


def _get_loader_cls(ext: str):
    """Return the appropriate loader class for a file extension."""
    return {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".md": TextLoader,
        ".docx": Docx2txtLoader,
    }.get(ext, TextLoader)
