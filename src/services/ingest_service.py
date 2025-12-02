"""Ingestion service for processing repositories."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from src.core.config import settings
from src.core.logging import get_logger
from src.embeddings.embedder import Embedder
from src.ingestion.chunker import Chunker
from src.ingestion.file_filter import FileFilter
from src.ingestion.repo_downloader import RepoDownloader
from src.storage.layout import StorageLayout
from src.vectorstore.faiss_store import FAISSStore

logger = get_logger(__name__)


@dataclass
class IngestResult:
    """Result of repository ingestion."""

    repo_id: str
    status: str
    message: str
    stats: dict[str, Any]


class IngestService:
    """Service for ingesting GitHub repositories."""

    def __init__(
        self,
        storage: Optional[StorageLayout] = None,
        embedder: Optional[Embedder] = None,
    ):
        """Initialize ingest service.

        Args:
            storage: Storage layout instance
            embedder: Embedder instance
        """
        self.storage = storage or StorageLayout()
        self.embedder = embedder or Embedder()
        self.downloader = RepoDownloader()
        self.chunker = Chunker()

    async def ingest(
        self,
        repo_url: str,
        ref: Optional[str] = None,
        include: Optional[list[str]] = None,
        exclude: Optional[list[str]] = None,
        max_files: Optional[int] = None,
        max_mb: Optional[int] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> IngestResult:
        """Ingest a GitHub repository.

        Args:
            repo_url: GitHub repository URL
            ref: Branch, tag, or commit
            include: Include patterns
            exclude: Exclude patterns
            max_files: Maximum files to process
            max_mb: Maximum total size in MB
            progress_callback: Optional callback for progress updates

        Returns:
            IngestResult with status and stats
        """
        start_time = time.time()
        stats: dict[str, Any] = {}

        def update_progress(stage: str, progress: float) -> None:
            if progress_callback:
                progress_callback(stage, progress)

        try:
            # Generate repo ID
            repo_id = self.storage.generate_repo_id(repo_url, ref)
            logger.info("starting_ingestion", repo_id=repo_id, url=repo_url)
            update_progress("initializing", 0.0)

            # Check if already ingested
            if self.storage.repo_exists(repo_id):
                return IngestResult(
                    repo_id=repo_id,
                    status="exists",
                    message="Repository already ingested",
                    stats=self.storage.load_metadata(repo_id) or {},
                )

            # Step 1: Clone repository
            update_progress("cloning", 0.1)
            raw_dir = self.storage.get_raw_dir(repo_id)

            clone_start = time.time()
            self.downloader.clone(repo_url, raw_dir, ref=ref)
            stats["clone_time_ms"] = int((time.time() - clone_start) * 1000)

            # Step 2: Filter files
            update_progress("filtering", 0.3)
            file_filter = FileFilter(
                include=include,
                exclude=exclude,
                max_files=max_files or settings.max_files,
                max_total_mb=max_mb or settings.max_mb,
            )
            filtered_files = file_filter.filter_files(raw_dir)
            stats["files_found"] = len(filtered_files)

            if not filtered_files:
                return IngestResult(
                    repo_id=repo_id,
                    status="error",
                    message="No files matched filters",
                    stats=stats,
                )

            # Step 3: Read and chunk files
            update_progress("chunking", 0.5)
            files_content = []
            for file_path in filtered_files:
                content = file_filter.read_file_content(file_path)
                if content:
                    files_content.append((file_path, content))

            chunks = self.chunker.chunk_files(files_content, raw_dir)
            stats["chunks_created"] = len(chunks)

            if not chunks:
                return IngestResult(
                    repo_id=repo_id,
                    status="error",
                    message="No chunks created from files",
                    stats=stats,
                )

            # Step 4: Generate embeddings
            update_progress("embedding", 0.7)
            embed_start = time.time()
            documents = [chunk.content for chunk in chunks]
            embeddings = self.embedder.embed_documents(documents)
            stats["embedding_time_ms"] = int((time.time() - embed_start) * 1000)

            # Step 5: Build and save index
            update_progress("indexing", 0.9)
            store = FAISSStore(dimension=self.embedder.dimension)
            store.build_index(embeddings, chunks)

            index_path = self.storage.get_index_path(repo_id)
            docstore_path = self.storage.get_docstore_path(repo_id)
            store.save(index_path, docstore_path)

            # Save metadata
            stats["total_time_ms"] = int((time.time() - start_time) * 1000)
            metadata = {
                "repo_id": repo_id,
                "repo_url": repo_url,
                "ref": ref or "default",
                "files_processed": len(filtered_files),
                "chunks_created": len(chunks),
                "embedding_dimension": self.embedder.dimension,
                "ingested_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **stats,
            }
            self.storage.save_metadata(repo_id, metadata)

            update_progress("complete", 1.0)
            logger.info("ingestion_complete", repo_id=repo_id, stats=stats)

            return IngestResult(
                repo_id=repo_id,
                status="completed",
                message="Repository ingested successfully",
                stats=metadata,
            )

        except ValueError as e:
            logger.error("ingestion_validation_error", error=str(e))
            return IngestResult(
                repo_id="",
                status="error",
                message=str(e),
                stats=stats,
            )

        except Exception as e:
            logger.exception("ingestion_failed", error=str(e))
            return IngestResult(
                repo_id="",
                status="error",
                message=f"Ingestion failed: {str(e)}",
                stats=stats,
            )

    def list_repos(self) -> list[dict[str, Any]]:
        """List all ingested repositories.

        Returns:
            List of repository metadata
        """
        return self.storage.list_repos()

    def delete_repo(self, repo_id: str) -> bool:
        """Delete an ingested repository.

        Args:
            repo_id: Repository identifier

        Returns:
            True if deleted
        """
        deleted = self.storage.delete_repo(repo_id)
        if deleted:
            logger.info("repo_deleted", repo_id=repo_id)
        return deleted

    def get_repo(self, repo_id: str) -> Optional[dict[str, Any]]:
        """Get repository metadata.

        Args:
            repo_id: Repository identifier

        Returns:
            Repository metadata or None
        """
        return self.storage.load_metadata(repo_id)

    def get_repo_files(
        self,
        repo_id: str,
        path: str = "",
    ) -> list[dict[str, Any]]:
        """List files in a repository.

        Args:
            repo_id: Repository identifier
            path: Relative path within repo

        Returns:
            List of file/directory entries
        """
        raw_dir = self.storage.get_raw_dir(repo_id)
        target_dir = raw_dir / path if path else raw_dir

        if not target_dir.exists() or not target_dir.is_relative_to(raw_dir):
            return []

        entries = []
        for item in sorted(target_dir.iterdir()):
            rel_path = str(item.relative_to(raw_dir))
            entries.append({
                "name": item.name,
                "path": rel_path,
                "type": "directory" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None,
            })

        return entries

    def read_file(
        self,
        repo_id: str,
        file_path: str,
        max_size: int = 100000,
    ) -> Optional[str]:
        """Read a file from a repository.

        Args:
            repo_id: Repository identifier
            file_path: Relative file path
            max_size: Maximum file size to read

        Returns:
            File content or None
        """
        raw_dir = self.storage.get_raw_dir(repo_id)
        full_path = raw_dir / file_path

        if not full_path.exists() or not full_path.is_relative_to(raw_dir):
            return None

        if full_path.stat().st_size > max_size:
            return None

        try:
            return full_path.read_text(encoding="utf-8")
        except Exception:
            return None
