"""Tests for the file filter module."""

import tempfile
from pathlib import Path

import pytest

from src.ingestion.file_filter import FileFilter


class TestFileFilter:
    """Tests for FileFilter."""

    def test_default_include_patterns(self):
        """Test default include patterns."""
        filter = FileFilter()
        assert "*.py" in filter.include
        assert "*.js" in filter.include
        assert "*.md" in filter.include

    def test_default_exclude_patterns(self):
        """Test default exclude patterns."""
        filter = FileFilter()
        # Check some patterns are excluded
        assert any("node_modules" in p for p in filter.exclude)
        assert any(".git" in p for p in filter.exclude)

    def test_custom_include_patterns(self):
        """Test custom include patterns."""
        filter = FileFilter(include=["*.txt", "*.log"])
        assert filter.include == ["*.txt", "*.log"]

    def test_matches_pattern(self):
        """Test pattern matching."""
        filter = FileFilter()

        # Should match
        assert filter._matches_pattern("test.py", ["*.py"])
        assert filter._matches_pattern("src/main.py", ["*.py"])
        assert filter._matches_pattern("node_modules/pkg/file.js", ["node_modules/*"])

        # Should not match
        assert not filter._matches_pattern("test.py", ["*.js"])
        assert not filter._matches_pattern("src/main.py", ["tests/*"])

    def test_is_binary(self):
        """Test binary file detection."""
        filter = FileFilter()

        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"Hello, world!")
            text_path = Path(f.name)

        with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as f:
            f.write(b"\x89PNG\r\n\x1a\n")  # PNG header
            binary_path = Path(f.name)

        try:
            assert not filter._is_binary(text_path)
            assert filter._is_binary(binary_path)
        finally:
            text_path.unlink()
            binary_path.unlink()

    def test_filter_files(self):
        """Test filtering files in a directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # Create test files
            (tmppath / "main.py").write_text("print('hello')")
            (tmppath / "readme.md").write_text("# README")
            (tmppath / "data.bin").write_bytes(b"\x00\x01\x02")
            (tmppath / "node_modules").mkdir()
            (tmppath / "node_modules" / "pkg.js").write_text("// pkg")

            filter = FileFilter(max_files=100)
            files = filter.filter_files(tmppath)

            file_names = [f.name for f in files]

            assert "main.py" in file_names
            assert "readme.md" in file_names
            assert "data.bin" not in file_names  # Binary
            assert "pkg.js" not in file_names  # node_modules excluded

    def test_max_file_size(self):
        """Test max file size limit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # Create small file
            (tmppath / "small.py").write_text("x = 1")

            # Create large file
            (tmppath / "large.py").write_text("x = 1\n" * 1000000)  # ~6MB

            filter = FileFilter(max_file_size_mb=1.0)
            files = filter.filter_files(tmppath)

            file_names = [f.name for f in files]

            assert "small.py" in file_names
            assert "large.py" not in file_names

    def test_max_files_limit(self):
        """Test max files limit."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # Create many files
            for i in range(20):
                (tmppath / f"file{i:02d}.py").write_text(f"x = {i}")

            filter = FileFilter(max_files=5)
            files = filter.filter_files(tmppath)

            assert len(files) == 5

    def test_read_file_content(self):
        """Test reading file content."""
        filter = FileFilter()

        with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="w") as f:
            f.write("print('hello')")
            path = Path(f.name)

        try:
            content = filter.read_file_content(path)
            assert content == "print('hello')"
        finally:
            path.unlink()

    def test_read_file_content_encodings(self):
        """Test reading files with different encodings."""
        filter = FileFilter()

        # UTF-8 file
        with tempfile.NamedTemporaryFile(suffix=".py", delete=False, mode="wb") as f:
            f.write("# -*- coding: utf-8 -*-\nprint('héllo')".encode("utf-8"))
            path = Path(f.name)

        try:
            content = filter.read_file_content(path)
            assert "héllo" in content
        finally:
            path.unlink()
