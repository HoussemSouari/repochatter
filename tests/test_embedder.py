"""Tests for the embedder module."""

import pytest
from unittest.mock import MagicMock, patch

import numpy as np


class TestEmbedder:
    """Tests for Embedder class."""

    def test_embedder_initialization(self):
        """Test embedder initializes correctly."""
        with patch("src.embeddings.embedder.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_st.return_value = mock_model

            from src.embeddings.embedder import Embedder

            embedder = Embedder(model_name="test-model")
            assert embedder.model_name == "test-model"

    def test_embed_query_adds_prefix(self):
        """Test that e5 queries get proper prefix."""
        with patch("src.embeddings.embedder.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_model.encode.return_value = np.zeros(384)
            mock_st.return_value = mock_model

            from src.embeddings.embedder import Embedder

            embedder = Embedder(model_name="intfloat/e5-small-v2")
            embedder.embed_query("test query")

            # Check that encode was called with prefixed query
            call_args = mock_model.encode.call_args
            assert call_args[0][0].startswith("query: ")

    def test_embed_documents_adds_prefix(self):
        """Test that e5 documents get proper prefix."""
        with patch("src.embeddings.embedder.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_model.encode.return_value = np.zeros((2, 384))
            mock_st.return_value = mock_model

            from src.embeddings.embedder import Embedder

            embedder = Embedder(model_name="intfloat/e5-small-v2")
            embedder.embed_documents(["doc1", "doc2"])

            # Check that encode was called with prefixed documents
            call_args = mock_model.encode.call_args
            docs = call_args[0][0]
            assert all(d.startswith("passage: ") for d in docs)

    def test_embed_documents_empty(self):
        """Test embedding empty document list."""
        with patch("src.embeddings.embedder.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_st.return_value = mock_model

            from src.embeddings.embedder import Embedder

            embedder = Embedder()
            result = embedder.embed_documents([])

            assert len(result) == 0

    def test_dimension_property(self):
        """Test dimension property."""
        with patch("src.embeddings.embedder.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_st.return_value = mock_model

            from src.embeddings.embedder import Embedder

            embedder = Embedder()
            dim = embedder.dimension

            assert dim == 384

    def test_compute_similarity(self):
        """Test similarity computation."""
        with patch("src.embeddings.embedder.SentenceTransformer") as mock_st:
            mock_model = MagicMock()
            mock_model.get_sentence_embedding_dimension.return_value = 384
            mock_st.return_value = mock_model

            from src.embeddings.embedder import Embedder

            embedder = Embedder()

            # Create normalized test vectors
            query = np.array([1.0, 0.0, 0.0])
            docs = np.array([
                [1.0, 0.0, 0.0],  # Same as query
                [0.0, 1.0, 0.0],  # Orthogonal
            ])

            similarities = embedder.compute_similarity(query, docs)

            assert len(similarities) == 2
            assert similarities[0] == pytest.approx(1.0)  # Same vector
            assert similarities[1] == pytest.approx(0.0)  # Orthogonal
