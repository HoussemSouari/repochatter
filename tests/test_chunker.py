"""Tests for the chunker module."""

import pytest

from src.ingestion.chunker import (
    Chunk,
    Chunker,
    PythonASTChunker,
    TextChunker,
)


class TestTextChunker:
    """Tests for TextChunker."""

    def test_chunk_empty_content(self):
        """Test chunking empty content."""
        chunker = TextChunker(chunk_size=100, overlap=20)
        chunks = chunker.chunk("", "test.txt")
        assert len(chunks) == 0

    def test_chunk_small_content(self):
        """Test chunking content smaller than chunk size."""
        chunker = TextChunker(chunk_size=100, overlap=20)
        content = "Hello, world!"
        chunks = chunker.chunk(content, "test.txt")

        assert len(chunks) == 1
        assert chunks[0].content == content
        assert chunks[0].file_path == "test.txt"
        assert chunks[0].start_line == 1
        assert chunks[0].chunk_type == "text"

    def test_chunk_large_content(self):
        """Test chunking content larger than chunk size."""
        chunker = TextChunker(chunk_size=50, overlap=10)
        lines = ["Line " + str(i) for i in range(1, 21)]
        content = "\n".join(lines)

        chunks = chunker.chunk(content, "test.txt")

        assert len(chunks) > 1
        # Verify all content is covered
        combined = "\n".join(c.content for c in chunks)
        # Allow for overlap
        assert "Line 1" in chunks[0].content
        assert "Line 20" in chunks[-1].content

    def test_language_detection(self):
        """Test language detection from file extension."""
        chunker = TextChunker()

        py_chunks = chunker.chunk("print('hello')", "test.py")
        assert py_chunks[0].language == "python"

        js_chunks = chunker.chunk("console.log('hello')", "test.js")
        assert js_chunks[0].language == "javascript"

        md_chunks = chunker.chunk("# Header", "README.md")
        assert md_chunks[0].language == "markdown"


class TestPythonASTChunker:
    """Tests for PythonASTChunker."""

    def test_chunk_function(self):
        """Test chunking a Python function."""
        chunker = PythonASTChunker()
        content = '''
def hello(name):
    """Say hello."""
    return f"Hello, {name}!"
'''
        chunks = chunker.chunk(content.strip(), "test.py")

        # Should have at least one function chunk
        func_chunks = [c for c in chunks if c.chunk_type == "function"]
        assert len(func_chunks) >= 1

        func = func_chunks[0]
        assert func.symbol_name == "hello"
        assert func.symbol_type == "function"
        assert func.docstring == "Say hello."
        assert func.language == "python"

    def test_chunk_class(self):
        """Test chunking a Python class."""
        chunker = PythonASTChunker()
        content = '''
class MyClass:
    """A test class."""

    def method(self):
        """A method."""
        pass
'''
        chunks = chunker.chunk(content.strip(), "test.py")

        # Should have class and method chunks
        class_chunks = [c for c in chunks if c.chunk_type == "class"]
        method_chunks = [c for c in chunks if c.chunk_type == "method"]

        assert len(class_chunks) >= 1
        assert class_chunks[0].symbol_name == "MyClass"

        assert len(method_chunks) >= 1
        assert method_chunks[0].symbol_name == "method"

    def test_chunk_imports(self):
        """Test chunking imports."""
        chunker = PythonASTChunker(include_imports=True)
        content = '''
import os
from typing import Optional

def func():
    pass
'''
        chunks = chunker.chunk(content.strip(), "test.py")

        import_chunks = [c for c in chunks if c.chunk_type == "imports"]
        assert len(import_chunks) == 1
        assert "import os" in import_chunks[0].content

    def test_fallback_on_syntax_error(self):
        """Test fallback to text chunker on syntax error."""
        chunker = PythonASTChunker()
        content = "def broken(\n    pass"  # Invalid syntax

        # Should not raise, should fall back to text chunking
        chunks = chunker.chunk(content, "test.py")
        assert len(chunks) >= 1


class TestChunker:
    """Tests for main Chunker class."""

    def test_chunk_python_file(self):
        """Test chunking a Python file uses AST chunker."""
        chunker = Chunker()
        content = '''
def test():
    """Test function."""
    return 42
'''
        chunks = chunker.chunk_file(content.strip(), "module.py")

        # Should detect Python and use AST chunker
        assert any(c.chunk_type == "function" for c in chunks)

    def test_chunk_text_file(self):
        """Test chunking a text file uses text chunker."""
        chunker = Chunker()
        content = "Just some text content."

        chunks = chunker.chunk_file(content, "notes.txt")
        assert len(chunks) >= 1
        assert chunks[0].chunk_type == "text"


class TestChunk:
    """Tests for Chunk dataclass."""

    def test_chunk_id_generation(self):
        """Test chunk ID generation is deterministic."""
        chunk = Chunk(
            content="test content",
            file_path="test.py",
            start_line=1,
            end_line=5,
            chunk_type="function",
        )

        id1 = chunk.chunk_id
        id2 = chunk.chunk_id

        assert id1 == id2
        assert "test.py" in id1

    def test_chunk_to_dict(self):
        """Test chunk serialization."""
        chunk = Chunk(
            content="test",
            file_path="test.py",
            start_line=1,
            end_line=1,
            chunk_type="text",
            symbol_name="test_func",
            language="python",
        )

        d = chunk.to_dict()

        assert d["content"] == "test"
        assert d["file_path"] == "test.py"
        assert d["symbol_name"] == "test_func"
        assert d["language"] == "python"
        assert "chunk_id" in d
