"""Embedding generation using sentence-transformers."""

from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)


class Embedder:
    """Generate embeddings using local CPU model."""

    def __init__(self, model_name: Optional[str] = None):
        """Initialize the embedder.

        Args:
            model_name: HuggingFace model name (defaults to settings.embedding_model)
        """
        self.model_name = model_name or settings.embedding_model
        self._model: Optional[SentenceTransformer] = None
        self._dimension: Optional[int] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the embedding model."""
        if self._model is None:
            logger.info("loading_embedding_model", model=self.model_name)
            self._model = SentenceTransformer(
                self.model_name,
                device="cpu",
            )
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(
                "embedding_model_loaded",
                model=self.model_name,
                dimension=self._dimension,
            )
        return self._model

    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        if self._dimension is None:
            _ = self.model  # Load model to get dimension
        return self._dimension or 384  # Default for e5-small

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query string.

        For e5 models, queries should be prefixed with "query: "

        Args:
            query: Query text

        Returns:
            Embedding vector as numpy array
        """
        # e5 models expect "query: " prefix for queries
        if "e5" in self.model_name.lower():
            query = f"query: {query}"

        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embedding

    def embed_documents(
        self,
        documents: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> np.ndarray:
        """Embed multiple documents.

        For e5 models, passages should be prefixed with "passage: "

        Args:
            documents: List of document texts
            batch_size: Batch size for encoding
            show_progress: Show progress bar

        Returns:
            Embeddings as numpy array of shape (n_docs, dimension)
        """
        if not documents:
            return np.array([])

        # e5 models expect "passage: " prefix for documents
        if "e5" in self.model_name.lower():
            documents = [f"passage: {doc}" for doc in documents]

        logger.info(
            "embedding_documents",
            num_documents=len(documents),
            batch_size=batch_size,
        )

        embeddings = self.model.encode(
            documents,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )

        logger.info(
            "documents_embedded",
            num_documents=len(documents),
            embedding_shape=embeddings.shape,
        )

        return embeddings

    def embed_chunks(
        self,
        chunks: list[dict],
        content_key: str = "content",
        batch_size: int = 32,
    ) -> np.ndarray:
        """Embed chunks with their content.

        Args:
            chunks: List of chunk dictionaries
            content_key: Key for content in chunk dict
            batch_size: Batch size for encoding

        Returns:
            Embeddings as numpy array
        """
        documents = [chunk[content_key] for chunk in chunks]
        return self.embed_documents(documents, batch_size=batch_size)

    def compute_similarity(
        self,
        query_embedding: np.ndarray,
        document_embeddings: np.ndarray,
    ) -> np.ndarray:
        """Compute cosine similarity between query and documents.

        Args:
            query_embedding: Query embedding vector
            document_embeddings: Document embeddings matrix

        Returns:
            Similarity scores as numpy array
        """
        # Embeddings are already normalized, so dot product = cosine similarity
        return np.dot(document_embeddings, query_embedding)
