"""Tests for the retriever module."""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np


class TestRetriever:
    """Tests for Retriever class."""

    @pytest.fixture
    def mock_embedder(self):
        """Create mock embedder."""
        embedder = MagicMock()
        embedder.dimension = 384
        embedder.embed_query.return_value = np.random.rand(384).astype(np.float32)
        return embedder

    @pytest.fixture
    def mock_storage(self):
        """Create mock storage."""
        storage = MagicMock()
        storage.get_index_path.return_value = MagicMock()
        storage.get_docstore_path.return_value = MagicMock()
        storage.repo_exists.return_value = True
        return storage

    def test_retrieve_formats_results(self, mock_embedder, mock_storage):
        """Test retrieve returns properly formatted results."""
        with patch("src.retrieval.retriever.FAISSStore") as mock_store_class:
            mock_store = MagicMock()
            mock_store.load.return_value = True
            mock_store.search.return_value = [
                (
                    {
                        "chunk_id": "test:1-10:abc",
                        "content": "def hello(): pass",
                        "file_path": "main.py",
                        "start_line": 1,
                        "end_line": 10,
                        "symbol_name": "hello",
                        "chunk_type": "function",
                    },
                    0.95,
                ),
            ]
            mock_store.search_with_mmr.return_value = mock_store.search.return_value
            mock_store_class.return_value = mock_store

            from src.retrieval.retriever import Retriever

            retriever = Retriever(embedder=mock_embedder, storage=mock_storage)
            results = retriever.retrieve("test_repo", "how does hello work?")

            assert len(results) == 1
            assert results[0]["file_path"] == "main.py"
            assert results[0]["score"] == 0.95
            assert results[0]["symbol_name"] == "hello"

    def test_retrieve_applies_per_file_limit(self, mock_embedder, mock_storage):
        """Test retrieve limits chunks per file."""
        with patch("src.retrieval.retriever.FAISSStore") as mock_store_class:
            mock_store = MagicMock()
            mock_store.load.return_value = True
            # Return 5 chunks from same file
            search_results = [
                ({"file_path": "main.py", "start_line": i, "end_line": i+5}, 0.9-i*0.1)
                for i in range(5)
            ]
            mock_store.search.return_value = search_results
            mock_store.search_with_mmr.return_value = search_results
            mock_store_class.return_value = mock_store

            from src.retrieval.retriever import Retriever

            retriever = Retriever(embedder=mock_embedder, storage=mock_storage)
            results = retriever.retrieve("test_repo", "test", max_per_file=2)

            # Should only get 2 chunks from the file
            assert len(results) == 2

    def test_get_context_for_llm(self, mock_embedder, mock_storage):
        """Test context formatting for LLM."""
        from src.retrieval.retriever import Retriever

        retriever = Retriever(embedder=mock_embedder, storage=mock_storage)

        results = [
            {
                "chunk": {
                    "content": "def hello(): pass",
                    "file_path": "main.py",
                    "start_line": 1,
                    "end_line": 1,
                    "symbol_name": "hello",
                },
                "score": 0.9,
            }
        ]

        context = retriever.get_context_for_llm(results)

        assert "main.py" in context
        assert "hello" in context
        assert "def hello()" in context

    def test_format_sources(self, mock_embedder, mock_storage):
        """Test source formatting for API response."""
        from src.retrieval.retriever import Retriever

        retriever = Retriever(embedder=mock_embedder, storage=mock_storage)

        results = [
            {
                "file_path": "main.py",
                "start_line": 1,
                "end_line": 10,
                "symbol_name": "hello",
                "score": 0.95,
                "chunk_type": "function",
            }
        ]

        sources = retriever.format_sources(results)

        assert len(sources) == 1
        assert sources[0]["path"] == "main.py"
        assert sources[0]["score"] == 0.95
        assert sources[0]["symbol"] == "hello"

    def test_retrieve_repo_not_found(self, mock_embedder, mock_storage):
        """Test retrieve raises error for missing repo."""
        with patch("src.retrieval.retriever.FAISSStore") as mock_store_class:
            mock_store = MagicMock()
            mock_store.load.return_value = False
            mock_store_class.return_value = mock_store

            from src.retrieval.retriever import Retriever

            retriever = Retriever(embedder=mock_embedder, storage=mock_storage)

            with pytest.raises(ValueError, match="not found"):
                retriever.retrieve("nonexistent", "test")
