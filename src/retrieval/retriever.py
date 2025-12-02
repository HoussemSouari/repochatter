"""Retriever for semantic search with MMR support."""

from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.core.config import settings
from src.core.logging import get_logger
from src.embeddings.embedder import Embedder
from src.vectorstore.faiss_store import FAISSStore
from src.storage.layout import StorageLayout

logger = get_logger(__name__)


class Retriever:
    """Retriever for semantic search over repository chunks."""

    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        storage: Optional[StorageLayout] = None,
    ):
        """Initialize retriever.

        Args:
            embedder: Embedder instance (created if not provided)
            storage: Storage layout instance (created if not provided)
        """
        self.embedder = embedder or Embedder()
        self.storage = storage or StorageLayout()
        self._stores: dict[str, FAISSStore] = {}

    def _get_store(self, repo_id: str) -> FAISSStore:
        """Get or load FAISS store for a repository.

        Args:
            repo_id: Repository identifier

        Returns:
            FAISSStore instance

        Raises:
            ValueError: If repository not found
        """
        if repo_id in self._stores:
            return self._stores[repo_id]

        store = FAISSStore(dimension=self.embedder.dimension)
        index_path = self.storage.get_index_path(repo_id)
        docstore_path = self.storage.get_docstore_path(repo_id)

        if not store.load(index_path, docstore_path):
            raise ValueError(f"Repository not found: {repo_id}")

        self._stores[repo_id] = store
        return store

    def retrieve(
        self,
        repo_id: str,
        query: str,
        top_k: int = settings.default_top_k,
        use_mmr: bool = settings.use_mmr,
        max_per_file: int = 2,
    ) -> list[dict[str, Any]]:
        """Retrieve relevant chunks for a query.

        Args:
            repo_id: Repository identifier
            query: Query text
            top_k: Number of results to return
            use_mmr: Use MMR for diversity
            max_per_file: Maximum chunks per file

        Returns:
            List of result dictionaries with chunk and score
        """
        logger.info(
            "retrieving",
            repo_id=repo_id,
            query=query[:100],
            top_k=top_k,
            use_mmr=use_mmr,
        )

        store = self._get_store(repo_id)
        query_embedding = self.embedder.embed_query(query)

        # Get candidates
        if use_mmr:
            results = store.search_with_mmr(
                query_embedding,
                top_k=top_k * 2,  # Fetch more for diversity
                fetch_k=50,
                lambda_mult=0.7,
            )
        else:
            results = store.search(query_embedding, top_k=top_k * 2)

        # Apply per-file limit
        file_counts: dict[str, int] = {}
        filtered_results = []

        for doc, score in results:
            file_path = doc.get("file_path", "")
            if file_counts.get(file_path, 0) < max_per_file:
                file_counts[file_path] = file_counts.get(file_path, 0) + 1
                filtered_results.append({
                    "chunk": doc,
                    "score": score,
                    "file_path": file_path,
                    "start_line": doc.get("start_line"),
                    "end_line": doc.get("end_line"),
                    "symbol_name": doc.get("symbol_name"),
                    "chunk_type": doc.get("chunk_type"),
                })

            if len(filtered_results) >= top_k:
                break

        logger.info(
            "retrieved",
            num_results=len(filtered_results),
            files_covered=len(file_counts),
        )

        return filtered_results

    def get_context_for_llm(
        self,
        results: list[dict[str, Any]],
        max_chars: int = 8000,
    ) -> str:
        """Format retrieval results as context for LLM.

        Args:
            results: Retrieval results
            max_chars: Maximum context characters

        Returns:
            Formatted context string
        """
        context_parts = []
        total_chars = 0

        for i, result in enumerate(results, 1):
            chunk = result["chunk"]
            file_path = chunk.get("file_path", "unknown")
            start_line = chunk.get("start_line", "?")
            end_line = chunk.get("end_line", "?")
            symbol = chunk.get("symbol_name", "")
            content = chunk.get("content", "")

            # Format header
            header = f"[{i}] {file_path}"
            if symbol:
                header += f" ({symbol})"
            header += f" lines {start_line}-{end_line}"

            # Build context entry
            entry = f"{header}\n```\n{content}\n```\n"

            if total_chars + len(entry) > max_chars:
                # Truncate content if needed
                remaining = max_chars - total_chars - len(header) - 20
                if remaining > 100:
                    truncated_content = content[:remaining] + "..."
                    entry = f"{header}\n```\n{truncated_content}\n```\n"
                    context_parts.append(entry)
                break

            context_parts.append(entry)
            total_chars += len(entry)

        return "\n".join(context_parts)

    def format_sources(
        self,
        results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Format sources for API response.

        Args:
            results: Retrieval results

        Returns:
            List of source dictionaries
        """
        sources = []
        for result in results:
            sources.append({
                "path": result.get("file_path", ""),
                "symbol": result.get("symbol_name"),
                "start_line": result.get("start_line"),
                "end_line": result.get("end_line"),
                "score": round(result.get("score", 0), 3),
                "chunk_type": result.get("chunk_type"),
            })
        return sources

    def reload_store(self, repo_id: str) -> None:
        """Reload store from disk.

        Args:
            repo_id: Repository identifier
        """
        if repo_id in self._stores:
            del self._stores[repo_id]
        self._get_store(repo_id)

    def clear_cache(self) -> None:
        """Clear all cached stores."""
        self._stores.clear()
