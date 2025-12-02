"""FAISS vector store with JSONL docstore."""

import json
from pathlib import Path
from typing import Any, Optional

import faiss
import numpy as np

from src.core.logging import get_logger
from src.ingestion.chunker import Chunk

logger = get_logger(__name__)


class FAISSStore:
    """FAISS-based vector store with persistent storage."""

    def __init__(self, dimension: int = 384):
        """Initialize FAISS store.

        Args:
            dimension: Embedding dimension
        """
        self.dimension = dimension
        self.index: Optional[faiss.IndexFlatIP] = None
        self.documents: list[dict] = []

    def build_index(
        self,
        embeddings: np.ndarray,
        chunks: list[Chunk],
    ) -> None:
        """Build FAISS index from embeddings and chunks.

        Args:
            embeddings: Embedding vectors (n_docs, dimension)
            chunks: Corresponding chunk objects
        """
        if len(embeddings) == 0:
            logger.warning("no_embeddings_to_index")
            return

        # Ensure embeddings are float32 and contiguous
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))

        # Create index (Inner Product for normalized vectors = cosine similarity)
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)

        # Add vectors
        self.index.add(embeddings)

        # Store documents
        self.documents = [chunk.to_dict() for chunk in chunks]

        logger.info(
            "index_built",
            num_vectors=self.index.ntotal,
            dimension=self.dimension,
        )

    def save(self, index_path: Path, docstore_path: Path) -> None:
        """Save index and docstore to disk.

        Args:
            index_path: Path for FAISS index file
            docstore_path: Path for docstore JSONL file
        """
        if self.index is None:
            raise ValueError("No index to save")

        # Save FAISS index
        faiss.write_index(self.index, str(index_path))

        # Save docstore as JSONL
        with open(docstore_path, "w", encoding="utf-8") as f:
            for doc in self.documents:
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")

        logger.info(
            "index_saved",
            index_path=str(index_path),
            docstore_path=str(docstore_path),
            num_documents=len(self.documents),
        )

    def load(self, index_path: Path, docstore_path: Path) -> bool:
        """Load index and docstore from disk.

        Args:
            index_path: Path to FAISS index file
            docstore_path: Path to docstore JSONL file

        Returns:
            True if loaded successfully
        """
        if not index_path.exists() or not docstore_path.exists():
            logger.warning(
                "index_not_found",
                index_path=str(index_path),
                docstore_path=str(docstore_path),
            )
            return False

        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        self.dimension = self.index.d

        # Load docstore
        self.documents = []
        with open(docstore_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.documents.append(json.loads(line))

        logger.info(
            "index_loaded",
            num_vectors=self.index.ntotal,
            num_documents=len(self.documents),
            dimension=self.dimension,
        )

        return True

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> list[tuple[dict, float]]:
        """Search for similar documents.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return

        Returns:
            List of (document, score) tuples
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # Ensure query is properly shaped
        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1).astype(np.float32)
        )

        # Search
        scores, indices = self.index.search(query, min(top_k, self.index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.documents):
                results.append((self.documents[idx], float(score)))

        return results

    def search_with_mmr(
        self,
        query_embedding: np.ndarray,
        top_k: int = 8,
        fetch_k: int = 50,
        lambda_mult: float = 0.5,
    ) -> list[tuple[dict, float]]:
        """Search with Maximal Marginal Relevance for diversity.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            fetch_k: Number of candidates to fetch
            lambda_mult: Diversity parameter (0=max diversity, 1=max relevance)

        Returns:
            List of (document, score) tuples
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        # First, get top candidates
        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1).astype(np.float32)
        )
        scores, indices = self.index.search(query, min(fetch_k, self.index.ntotal))

        # Get embeddings for candidates
        candidate_embeddings = []
        valid_indices = []
        valid_scores = []

        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self.documents):
                # Reconstruct embedding from index
                embedding = np.zeros(self.dimension, dtype=np.float32)
                self.index.reconstruct(int(idx), embedding)
                candidate_embeddings.append(embedding)
                valid_indices.append(idx)
                valid_scores.append(score)

        if not candidate_embeddings:
            return []

        candidate_embeddings = np.array(candidate_embeddings)

        # MMR selection
        selected_indices = []
        remaining = list(range(len(valid_indices)))

        while len(selected_indices) < min(top_k, len(valid_indices)):
            if not remaining:
                break

            if not selected_indices:
                # First selection: highest relevance
                best_idx = max(remaining, key=lambda i: valid_scores[i])
            else:
                # Subsequent: balance relevance and diversity
                selected_embeddings = candidate_embeddings[selected_indices]

                best_score = float("-inf")
                best_idx = remaining[0]

                for idx in remaining:
                    # Relevance score (similarity to query)
                    relevance = valid_scores[idx]

                    # Diversity score (max similarity to selected)
                    similarities = np.dot(
                        selected_embeddings,
                        candidate_embeddings[idx],
                    )
                    max_sim = float(np.max(similarities))

                    # MMR score
                    mmr_score = lambda_mult * relevance - (1 - lambda_mult) * max_sim

                    if mmr_score > best_score:
                        best_score = mmr_score
                        best_idx = idx

            selected_indices.append(best_idx)
            remaining.remove(best_idx)

        # Build results
        results = []
        for idx in selected_indices:
            doc_idx = valid_indices[idx]
            results.append((self.documents[doc_idx], valid_scores[idx]))

        return results

    def get_stats(self) -> dict[str, Any]:
        """Get index statistics.

        Returns:
            Dictionary with index stats
        """
        return {
            "num_vectors": self.index.ntotal if self.index else 0,
            "dimension": self.dimension,
            "num_documents": len(self.documents),
        }
