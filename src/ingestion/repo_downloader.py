"""Repository downloader for cloning GitHub repositories."""

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from src.core.logging import get_logger

logger = get_logger(__name__)


class RepoDownloader:
    """Download and clone GitHub repositories."""

    GITHUB_PATTERN = re.compile(
        r"^https?://github\.com/([a-zA-Z0-9_.-]+)/([a-zA-Z0-9_.-]+?)(?:\.git)?/?$"
    )

    def __init__(self, timeout: int = 120):
        """Initialize the downloader.

        Args:
            timeout: Git clone timeout in seconds
        """
        self.timeout = timeout

    def validate_url(self, url: str) -> tuple[str, str]:
        """Validate and parse a GitHub repository URL.

        Args:
            url: Repository URL to validate

        Returns:
            Tuple of (owner, repo_name)

        Raises:
            ValueError: If URL is not a valid GitHub repository
        """
        # Normalize URL
        url = url.strip().rstrip("/")
        if url.endswith(".git"):
            url = url[:-4]

        match = self.GITHUB_PATTERN.match(url)
        if not match:
            raise ValueError(
                f"Invalid GitHub URL: {url}. "
                "Expected format: https://github.com/owner/repo"
            )

        owner, repo = match.groups()
        return owner, repo

    def clone(
        self,
        repo_url: str,
        target_dir: Path,
        ref: Optional[str] = None,
        depth: int = 1,
    ) -> Path:
        """Clone a GitHub repository.

        Args:
            repo_url: GitHub repository URL
            target_dir: Directory to clone into
            ref: Branch, tag, or commit to checkout
            depth: Clone depth (1 for shallow clone)

        Returns:
            Path to cloned repository

        Raises:
            ValueError: If URL is invalid
            RuntimeError: If clone fails
        """
        owner, repo = self.validate_url(repo_url)
        logger.info("cloning_repository", owner=owner, repo=repo, ref=ref)

        # Ensure target directory exists and is empty
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        # Build clone command
        clone_url = f"https://github.com/{owner}/{repo}.git"
        cmd = ["git", "clone", "--depth", str(depth)]

        if ref:
            cmd.extend(["--branch", ref])

        cmd.extend([clone_url, str(target_dir)])

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=True,
            )
            logger.info("clone_successful", path=str(target_dir))
            return target_dir

        except subprocess.TimeoutExpired:
            logger.error("clone_timeout", timeout=self.timeout)
            raise RuntimeError(f"Clone timed out after {self.timeout} seconds")

        except subprocess.CalledProcessError as e:
            logger.error("clone_failed", stderr=e.stderr)
            raise RuntimeError(f"Clone failed: {e.stderr}")

    def get_default_branch(self, repo_url: str) -> str:
        """Get the default branch of a repository.

        Args:
            repo_url: GitHub repository URL

        Returns:
            Default branch name
        """
        owner, repo = self.validate_url(repo_url)
        clone_url = f"https://github.com/{owner}/{repo}.git"

        try:
            result = subprocess.run(
                ["git", "ls-remote", "--symref", clone_url, "HEAD"],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )

            # Parse output like: ref: refs/heads/main	HEAD
            for line in result.stdout.strip().split("\n"):
                if line.startswith("ref:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        ref = parts[1]
                        return ref.replace("refs/heads/", "")

            return "main"  # Fallback

        except Exception as e:
            logger.warning("default_branch_detection_failed", error=str(e))
            return "main"

    def download_archive(
        self,
        repo_url: str,
        target_dir: Path,
        ref: str = "main",
    ) -> Path:
        """Download repository as a ZIP archive (alternative to clone).

        Args:
            repo_url: GitHub repository URL
            target_dir: Directory to extract into
            ref: Branch, tag, or commit

        Returns:
            Path to extracted repository
        """
        import zipfile
        import urllib.request

        owner, repo = self.validate_url(repo_url)
        logger.info("downloading_archive", owner=owner, repo=repo, ref=ref)

        archive_url = f"https://github.com/{owner}/{repo}/archive/refs/heads/{ref}.zip"

        # Ensure target directory exists
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        # Download to temp file
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            try:
                urllib.request.urlretrieve(archive_url, tmp.name)

                # Extract
                with zipfile.ZipFile(tmp.name, "r") as zf:
                    zf.extractall(target_dir)

                # Move contents from nested directory
                extracted_dirs = list(target_dir.iterdir())
                if len(extracted_dirs) == 1 and extracted_dirs[0].is_dir():
                    nested_dir = extracted_dirs[0]
                    for item in nested_dir.iterdir():
                        shutil.move(str(item), str(target_dir / item.name))
                    nested_dir.rmdir()

                logger.info("archive_extracted", path=str(target_dir))
                return target_dir

            finally:
                os.unlink(tmp.name)
