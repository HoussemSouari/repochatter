"""Storage layout utilities for managing data directories."""

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Optional

from src.core.config import settings


class StorageLayout:
    """Manage storage paths for repository data."""

    def __init__(self, base_dir: Optional[str] = None):
        """Initialize storage layout.

        Args:
            base_dir: Base directory for data storage (defaults to settings.data_dir)
        """
        self.base_dir = Path(base_dir or settings.data_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def generate_repo_id(repo_url: str, ref: Optional[str] = None) -> str:
        """Generate a stable, unique ID for a repository.

        Args:
            repo_url: GitHub repository URL
            ref: Branch, tag, or commit ref

        Returns:
            Unique repository identifier
        """
        # Extract owner/repo from URL
        pattern = r"github\.com[/:]([^/]+)/([^/.]+)"
        match = re.search(pattern, repo_url)
        if not match:
            raise ValueError(f"Invalid GitHub URL: {repo_url}")

        owner, repo = match.groups()
        repo = repo.rstrip(".git")

        # Create deterministic hash from URL + ref
        hash_input = f"{owner}/{repo}:{ref or 'main'}"
        hash_suffix = hashlib.sha256(hash_input.encode()).hexdigest()[:8]

        return f"{owner}_{repo}_{hash_suffix}"

    def get_repo_dir(self, repo_id: str) -> Path:
        """Get the directory path for a repository.

        Args:
            repo_id: Repository identifier

        Returns:
            Path to repository data directory
        """
        repo_dir = self.base_dir / repo_id
        repo_dir.mkdir(parents=True, exist_ok=True)
        return repo_dir

    def get_raw_dir(self, repo_id: str) -> Path:
        """Get the path for raw cloned repository files.

        Args:
            repo_id: Repository identifier

        Returns:
            Path to raw files directory
        """
        raw_dir = self.get_repo_dir(repo_id) / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        return raw_dir

    def get_index_path(self, repo_id: str) -> Path:
        """Get the path for FAISS index file.

        Args:
            repo_id: Repository identifier

        Returns:
            Path to FAISS index file
        """
        return self.get_repo_dir(repo_id) / "index.faiss"

    def get_docstore_path(self, repo_id: str) -> Path:
        """Get the path for document store file.

        Args:
            repo_id: Repository identifier

        Returns:
            Path to docstore JSONL file
        """
        return self.get_repo_dir(repo_id) / "docstore.jsonl"

    def get_metadata_path(self, repo_id: str) -> Path:
        """Get the path for repository metadata file.

        Args:
            repo_id: Repository identifier

        Returns:
            Path to metadata JSON file
        """
        return self.get_repo_dir(repo_id) / "meta.json"

    def save_metadata(self, repo_id: str, metadata: dict[str, Any]) -> None:
        """Save repository metadata.

        Args:
            repo_id: Repository identifier
            metadata: Metadata dictionary to save
        """
        meta_path = self.get_metadata_path(repo_id)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)

    def load_metadata(self, repo_id: str) -> Optional[dict[str, Any]]:
        """Load repository metadata.

        Args:
            repo_id: Repository identifier

        Returns:
            Metadata dictionary or None if not found
        """
        meta_path = self.get_metadata_path(repo_id)
        if not meta_path.exists():
            return None
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def delete_repo(self, repo_id: str) -> bool:
        """Delete all data for a repository.

        Args:
            repo_id: Repository identifier

        Returns:
            True if deleted, False if not found
        """
        repo_dir = self.base_dir / repo_id
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
            return True
        return False

    def list_repos(self) -> list[dict[str, Any]]:
        """List all ingested repositories.

        Returns:
            List of repository metadata dictionaries
        """
        repos = []
        if not self.base_dir.exists():
            return repos

        for repo_dir in self.base_dir.iterdir():
            if repo_dir.is_dir():
                metadata = self.load_metadata(repo_dir.name)
                if metadata:
                    repos.append(metadata)
        return repos

    def repo_exists(self, repo_id: str) -> bool:
        """Check if a repository has been ingested.

        Args:
            repo_id: Repository identifier

        Returns:
            True if repository exists
        """
        return self.get_index_path(repo_id).exists()

    def get_storage_size(self, repo_id: str) -> int:
        """Get total storage size for a repository in bytes.

        Args:
            repo_id: Repository identifier

        Returns:
            Total size in bytes
        """
        repo_dir = self.base_dir / repo_id
        if not repo_dir.exists():
            return 0
        total = 0
        for path in repo_dir.rglob("*"):
            if path.is_file():
                total += path.stat().st_size
        return total
