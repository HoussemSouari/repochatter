"""File filtering for repository ingestion."""

import fnmatch
import os
from pathlib import Path
from typing import Optional

from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)


class FileFilter:
    """Filter files for ingestion based on patterns and constraints."""

    # Default patterns to exclude
    DEFAULT_EXCLUDE = [
        # Version control
        ".git/*",
        ".git",
        ".svn/*",
        ".hg/*",
        # Dependencies
        "node_modules/*",
        "vendor/*",
        "venv/*",
        ".venv/*",
        "env/*",
        "__pycache__/*",
        "*.pyc",
        ".eggs/*",
        "*.egg-info/*",
        # Build outputs
        "dist/*",
        "build/*",
        "target/*",
        "out/*",
        "bin/*",
        "obj/*",
        # IDE and editor
        ".idea/*",
        ".vscode/*",
        "*.swp",
        "*.swo",
        # Logs and caches
        "*.log",
        ".cache/*",
        ".pytest_cache/*",
        ".mypy_cache/*",
        # Binary and media files
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.gif",
        "*.ico",
        "*.svg",
        "*.pdf",
        "*.zip",
        "*.tar",
        "*.gz",
        "*.rar",
        "*.exe",
        "*.dll",
        "*.so",
        "*.dylib",
        "*.whl",
        "*.pkl",
        "*.pickle",
        "*.bin",
        "*.dat",
        # Lock files
        "package-lock.json",
        "yarn.lock",
        "poetry.lock",
        "Pipfile.lock",
        "composer.lock",
        # Minified files
        "*.min.js",
        "*.min.css",
        # Generated files
        "*.map",
    ]

    # Default patterns to include (if specified, only these are included)
    DEFAULT_INCLUDE = [
        "*.py",
        "*.js",
        "*.ts",
        "*.jsx",
        "*.tsx",
        "*.java",
        "*.go",
        "*.rs",
        "*.rb",
        "*.php",
        "*.c",
        "*.cpp",
        "*.h",
        "*.hpp",
        "*.cs",
        "*.swift",
        "*.kt",
        "*.scala",
        "*.sh",
        "*.bash",
        "*.zsh",
        "*.sql",
        "*.md",
        "*.rst",
        "*.txt",
        "*.yaml",
        "*.yml",
        "*.json",
        "*.toml",
        "*.xml",
        "*.html",
        "*.css",
        "*.scss",
        "*.sass",
        "*.less",
        "Dockerfile",
        "Makefile",
        "*.make",
        ".env.example",
        "requirements.txt",
        "setup.py",
        "pyproject.toml",
        "package.json",
        "tsconfig.json",
        "README*",
        "CHANGELOG*",
        "LICENSE*",
    ]

    # Binary file signatures (magic bytes)
    BINARY_SIGNATURES = [
        b"\x89PNG",  # PNG
        b"\xff\xd8\xff",  # JPEG
        b"GIF8",  # GIF
        b"PK\x03\x04",  # ZIP
        b"\x1f\x8b",  # GZIP
        b"\x7fELF",  # ELF
        b"MZ",  # EXE
        b"%PDF",  # PDF
    ]

    def __init__(
        self,
        include: Optional[list[str]] = None,
        exclude: Optional[list[str]] = None,
        max_file_size_mb: float = 2.0,
        max_files: Optional[int] = None,
        max_total_mb: Optional[int] = None,
    ):
        """Initialize file filter.

        Args:
            include: Glob patterns to include (default: code files)
            exclude: Glob patterns to exclude (default: common excludes)
            max_file_size_mb: Maximum size per file in MB
            max_files: Maximum number of files to include
            max_total_mb: Maximum total size in MB
        """
        self.include = include if include else self.DEFAULT_INCLUDE
        self.exclude = exclude if exclude else []
        self.exclude.extend(self.DEFAULT_EXCLUDE)
        self.max_file_size_bytes = int(max_file_size_mb * 1024 * 1024)
        self.max_files = max_files or settings.max_files
        self.max_total_bytes = (max_total_mb or settings.max_mb) * 1024 * 1024

    def _matches_pattern(self, path: str, patterns: list[str]) -> bool:
        """Check if path matches any of the patterns.

        Args:
            path: Relative file path
            patterns: List of glob patterns

        Returns:
            True if matches any pattern
        """
        for pattern in patterns:
            if fnmatch.fnmatch(path, pattern):
                return True
            if fnmatch.fnmatch(os.path.basename(path), pattern):
                return True
            # Check each path component
            parts = Path(path).parts
            for i in range(len(parts)):
                partial = "/".join(parts[i:])
                if fnmatch.fnmatch(partial, pattern):
                    return True
        return False

    def _is_binary(self, file_path: Path) -> bool:
        """Check if a file is binary.

        Args:
            file_path: Path to file

        Returns:
            True if file appears to be binary
        """
        try:
            with open(file_path, "rb") as f:
                header = f.read(8)
                for sig in self.BINARY_SIGNATURES:
                    if header.startswith(sig):
                        return True
                # Check for null bytes (common in binary files)
                chunk = f.read(8192)
                if b"\x00" in chunk:
                    return True
            return False
        except Exception:
            return True  # Assume binary if can't read

    def _is_likely_generated(self, file_path: Path) -> bool:
        """Check if file appears to be generated/minified.

        Args:
            file_path: Path to file

        Returns:
            True if file appears to be generated
        """
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                first_lines = [f.readline() for _ in range(5)]

            content = "".join(first_lines)

            # Check for minified content (very long lines)
            for line in first_lines:
                if len(line) > 1000:
                    return True

            # Check for generated file markers
            markers = [
                "generated",
                "auto-generated",
                "do not edit",
                "machine generated",
            ]
            content_lower = content.lower()
            for marker in markers:
                if marker in content_lower:
                    return True

            return False
        except Exception:
            return False

    def filter_files(self, repo_path: Path) -> list[Path]:
        """Filter files in a repository.

        Args:
            repo_path: Path to repository root

        Returns:
            List of file paths that pass the filter
        """
        filtered_files = []
        total_size = 0
        skipped_stats = {
            "pattern": 0,
            "size": 0,
            "binary": 0,
            "generated": 0,
            "limit": 0,
        }

        logger.info("filtering_files", repo_path=str(repo_path))

        for file_path in sorted(repo_path.rglob("*")):
            if not file_path.is_file():
                continue

            # Get relative path for pattern matching
            try:
                rel_path = str(file_path.relative_to(repo_path))
            except ValueError:
                continue

            # Check exclude patterns first
            if self._matches_pattern(rel_path, self.exclude):
                skipped_stats["pattern"] += 1
                continue

            # Check include patterns
            if not self._matches_pattern(rel_path, self.include):
                skipped_stats["pattern"] += 1
                continue

            # Check file size
            try:
                file_size = file_path.stat().st_size
            except OSError:
                continue

            if file_size > self.max_file_size_bytes:
                skipped_stats["size"] += 1
                continue

            # Check total size limit
            if total_size + file_size > self.max_total_bytes:
                skipped_stats["limit"] += 1
                continue

            # Check if binary
            if self._is_binary(file_path):
                skipped_stats["binary"] += 1
                continue

            # Check if generated
            if self._is_likely_generated(file_path):
                skipped_stats["generated"] += 1
                continue

            # Check file count limit
            if len(filtered_files) >= self.max_files:
                skipped_stats["limit"] += 1
                break

            filtered_files.append(file_path)
            total_size += file_size

        logger.info(
            "files_filtered",
            total_files=len(filtered_files),
            total_size_mb=round(total_size / (1024 * 1024), 2),
            skipped=skipped_stats,
        )

        return filtered_files

    def read_file_content(self, file_path: Path) -> Optional[str]:
        """Read file content safely.

        Args:
            file_path: Path to file

        Returns:
            File content as string, or None if unreadable
        """
        encodings = ["utf-8", "latin-1", "cp1252"]
        for encoding in encodings:
            try:
                with open(file_path, "r", encoding=encoding) as f:
                    return f.read()
            except (UnicodeDecodeError, OSError):
                continue
        return None
