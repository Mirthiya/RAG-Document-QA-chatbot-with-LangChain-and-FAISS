"""
tests/test_document_loader.py
─────────────────────────────
Unit tests for document loading and chunking.
Run with: pytest tests/ -v
"""

import pytest
from langchain.schema import Document

from src.document_loader import split_documents
from src.utils import chunk_stats, compute_file_hash


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_docs():
    return [
        Document(
            page_content="LangChain is a framework for developing LLM applications. " * 50,
            metadata={"source": "langchain_intro.txt", "page": 0},
        ),
        Document(
            page_content="FAISS is Facebook's efficient similarity search library. " * 50,
            metadata={"source": "faiss_overview.txt", "page": 0},
        ),
    ]


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestSplitDocuments:
    def test_produces_chunks(self, sample_docs):
        chunks = split_documents(sample_docs)
        assert len(chunks) > len(sample_docs), "Should produce more chunks than input docs"

    def test_chunks_have_metadata(self, sample_docs):
        chunks = split_documents(sample_docs)
        for chunk in chunks:
            assert "source" in chunk.metadata
            assert "chunk_id" in chunk.metadata

    def test_chunk_size_respected(self, sample_docs):
        chunks = split_documents(sample_docs)
        for chunk in chunks:
            # Allow slight overflow due to splitter boundary logic
            assert len(chunk.page_content) <= 1200

    def test_source_preserved(self, sample_docs):
        chunks = split_documents(sample_docs)
        sources = {c.metadata["source"] for c in chunks}
        assert "langchain_intro.txt" in sources
        assert "faiss_overview.txt" in sources


class TestChunkStats:
    def test_stats_structure(self, sample_docs):
        chunks = split_documents(sample_docs)
        stats = chunk_stats(chunks)
        expected_keys = {
            "total_chunks", "total_chars", "avg_chunk_chars",
            "min_chunk_chars", "max_chunk_chars", "unique_sources", "sources"
        }
        assert expected_keys.issubset(stats.keys())

    def test_unique_sources_count(self, sample_docs):
        chunks = split_documents(sample_docs)
        stats = chunk_stats(chunks)
        assert stats["unique_sources"] == 2

    def test_empty_input(self):
        stats = chunk_stats([])
        assert stats == {}


class TestFileHash:
    def test_same_content_same_hash(self):
        data = b"hello world"
        assert compute_file_hash(data) == compute_file_hash(data)

    def test_different_content_different_hash(self):
        assert compute_file_hash(b"aaa") != compute_file_hash(b"bbb")

    def test_hash_length(self):
        h = compute_file_hash(b"test")
        assert len(h) == 64  # SHA-256 hex = 64 chars
