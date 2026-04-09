"""
utils.py
────────
Shared utility functions used across the project.
"""

import hashlib
import time
from functools import wraps
from typing import Any, Callable, List

from langchain.schema import Document


def compute_file_hash(file_bytes: bytes) -> str:
    """
    Return the SHA-256 hash of file bytes.
    Used to detect duplicate uploads without re-embedding.
    """
    return hashlib.sha256(file_bytes).hexdigest()


def format_sources(sources: List[dict]) -> str:
    """
    Format source citations into a readable markdown string.

    Args:
        sources: List of source metadata dicts from ask().

    Returns:
        Markdown-formatted string ready for Streamlit rendering.
    """
    if not sources:
        return ""

    lines = ["\n\n---\n📄 **Sources:**"]
    for i, src in enumerate(sources, 1):
        name = src.get("source", "Unknown")
        page = src.get("page", "")
        preview = src.get("preview", "")

        location = f"p.{page}" if page != "" else ""
        header = f"`{name}`" + (f" — {location}" if location else "")
        lines.append(f"\n**{i}.** {header}")
        if preview:
            lines.append(f"> {preview}…")

    return "\n".join(lines)


def count_tokens_approx(text: str) -> int:
    """
    Rough token count estimate (1 token ≈ 4 characters).
    Avoids importing tiktoken for a quick sanity check.
    """
    return len(text) // 4


def chunk_stats(chunks: List[Document]) -> dict:
    """
    Return basic statistics about a list of document chunks.

    Args:
        chunks: Chunked Document objects.

    Returns:
        Dict with count, total_chars, avg_chars, sources.
    """
    if not chunks:
        return {}

    char_counts = [len(c.page_content) for c in chunks]
    sources = list({c.metadata.get("source", "unknown") for c in chunks})

    return {
        "total_chunks": len(chunks),
        "total_chars": sum(char_counts),
        "avg_chunk_chars": int(sum(char_counts) / len(char_counts)),
        "min_chunk_chars": min(char_counts),
        "max_chunk_chars": max(char_counts),
        "unique_sources": len(sources),
        "sources": sorted(sources),
    }


def timer(func: Callable) -> Callable:
    """Decorator that prints the wall-clock time of a function call."""
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"[timer] {func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper
