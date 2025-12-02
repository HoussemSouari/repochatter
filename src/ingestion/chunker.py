"""Code chunking for repository ingestion."""

import ast
import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Chunk:
    """Represents a chunk of code or text."""

    content: str
    file_path: str
    start_line: int
    end_line: int
    chunk_type: str  # "function", "class", "method", "text"
    symbol_name: Optional[str] = None
    symbol_type: Optional[str] = None
    docstring: Optional[str] = None
    language: str = "text"
    metadata: dict = field(default_factory=dict)

    @property
    def chunk_id(self) -> str:
        """Generate unique ID for this chunk."""
        content_hash = hashlib.sha256(self.content.encode()).hexdigest()[:12]
        return f"{self.file_path}:{self.start_line}-{self.end_line}:{content_hash}"

    def to_dict(self) -> dict:
        """Convert chunk to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "file_path": self.file_path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "chunk_type": self.chunk_type,
            "symbol_name": self.symbol_name,
            "symbol_type": self.symbol_type,
            "docstring": self.docstring,
            "language": self.language,
            "metadata": self.metadata,
        }


class BaseChunker(ABC):
    """Abstract base class for chunkers."""

    @abstractmethod
    def chunk(self, content: str, file_path: str) -> list[Chunk]:
        """Chunk content into smaller pieces.

        Args:
            content: File content
            file_path: Relative file path

        Returns:
            List of chunks
        """
        pass


class TextChunker(BaseChunker):
    """Simple text-based chunker with overlap."""

    def __init__(
        self,
        chunk_size: int = settings.chunk_size,
        overlap: int = settings.chunk_overlap,
    ):
        """Initialize text chunker.

        Args:
            chunk_size: Target chunk size in characters
            overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, content: str, file_path: str) -> list[Chunk]:
        """Chunk content by character count with overlap.

        Args:
            content: File content
            file_path: Relative file path

        Returns:
            List of chunks
        """
        if not content.strip():
            return []

        chunks = []
        lines = content.split("\n")
        current_chunk = []
        current_size = 0
        start_line = 1

        # Detect language from extension
        language = self._detect_language(file_path)

        for i, line in enumerate(lines, 1):
            line_with_newline = line + "\n"
            line_len = len(line_with_newline)

            if current_size + line_len > self.chunk_size and current_chunk:
                # Save current chunk
                chunk_content = "".join(current_chunk).rstrip("\n")
                if chunk_content.strip():
                    chunks.append(
                        Chunk(
                            content=chunk_content,
                            file_path=file_path,
                            start_line=start_line,
                            end_line=i - 1,
                            chunk_type="text",
                            language=language,
                        )
                    )

                # Calculate overlap
                overlap_lines = []
                overlap_size = 0
                for prev_line in reversed(current_chunk):
                    if overlap_size + len(prev_line) > self.overlap:
                        break
                    overlap_lines.insert(0, prev_line)
                    overlap_size += len(prev_line)

                current_chunk = overlap_lines
                current_size = overlap_size
                start_line = i - len(overlap_lines)

            current_chunk.append(line_with_newline)
            current_size += line_len

        # Don't forget the last chunk
        if current_chunk:
            chunk_content = "".join(current_chunk).rstrip("\n")
            if chunk_content.strip():
                chunks.append(
                    Chunk(
                        content=chunk_content,
                        file_path=file_path,
                        start_line=start_line,
                        end_line=len(lines),
                        chunk_type="text",
                        language=language,
                    )
                )

        return chunks

    def _detect_language(self, file_path: str) -> str:
        """Detect language from file extension."""
        ext_map = {
            ".py": "python",
            ".js": "javascript",
            ".ts": "typescript",
            ".jsx": "javascript",
            ".tsx": "typescript",
            ".java": "java",
            ".go": "go",
            ".rs": "rust",
            ".rb": "ruby",
            ".php": "php",
            ".c": "c",
            ".cpp": "cpp",
            ".h": "c",
            ".hpp": "cpp",
            ".cs": "csharp",
            ".swift": "swift",
            ".kt": "kotlin",
            ".scala": "scala",
            ".sh": "bash",
            ".bash": "bash",
            ".zsh": "bash",
            ".sql": "sql",
            ".md": "markdown",
            ".rst": "restructuredtext",
            ".yaml": "yaml",
            ".yml": "yaml",
            ".json": "json",
            ".toml": "toml",
            ".xml": "xml",
            ".html": "html",
            ".css": "css",
        }
        ext = Path(file_path).suffix.lower()
        return ext_map.get(ext, "text")


class PythonASTChunker(BaseChunker):
    """AST-aware chunker for Python files."""

    def __init__(self, include_imports: bool = True, min_chunk_lines: int = 3):
        """Initialize Python AST chunker.

        Args:
            include_imports: Include import statements in chunks
            min_chunk_lines: Minimum lines for a valid chunk
        """
        self.include_imports = include_imports
        self.min_chunk_lines = min_chunk_lines
        self.text_chunker = TextChunker()

    def chunk(self, content: str, file_path: str) -> list[Chunk]:
        """Chunk Python content using AST parsing.

        Args:
            content: Python file content
            file_path: Relative file path

        Returns:
            List of chunks
        """
        try:
            tree = ast.parse(content)
        except SyntaxError as e:
            logger.warning(
                "ast_parse_failed",
                file_path=file_path,
                error=str(e),
            )
            # Fall back to text chunking
            return self.text_chunker.chunk(content, file_path)

        lines = content.split("\n")
        chunks = []

        # Extract module docstring
        module_docstring = ast.get_docstring(tree)
        if module_docstring:
            chunks.append(
                Chunk(
                    content=f'"""{module_docstring}"""',
                    file_path=file_path,
                    start_line=1,
                    end_line=self._count_docstring_lines(module_docstring),
                    chunk_type="docstring",
                    symbol_name="__module__",
                    symbol_type="module",
                    docstring=module_docstring,
                    language="python",
                )
            )

        # Extract imports as a single chunk
        if self.include_imports:
            imports = self._extract_imports(tree, lines)
            if imports:
                chunks.append(imports)

        # Extract functions and classes
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                chunk = self._extract_function(node, lines, file_path)
                if chunk:
                    chunks.append(chunk)

            elif isinstance(node, ast.ClassDef):
                # Extract class with methods
                class_chunks = self._extract_class(node, lines, file_path)
                chunks.extend(class_chunks)

        # If no chunks extracted, fall back to text chunking
        if not chunks:
            return self.text_chunker.chunk(content, file_path)

        return chunks

    def _extract_imports(
        self, tree: ast.Module, lines: list[str]
    ) -> Optional[Chunk]:
        """Extract import statements as a chunk."""
        import_lines = []
        start_line = None
        end_line = None

        for node in ast.iter_child_nodes(tree):
            if isinstance(node, ast.Import | ast.ImportFrom):
                if start_line is None:
                    start_line = node.lineno
                end_line = node.end_lineno or node.lineno
                import_lines.extend(lines[node.lineno - 1 : (node.end_lineno or node.lineno)])

        if import_lines:
            return Chunk(
                content="\n".join(import_lines),
                file_path="",  # Will be set by caller
                start_line=start_line or 1,
                end_line=end_line or 1,
                chunk_type="imports",
                symbol_name="__imports__",
                symbol_type="imports",
                language="python",
            )
        return None

    def _extract_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        lines: list[str],
        file_path: str,
    ) -> Optional[Chunk]:
        """Extract a function as a chunk."""
        start_line = node.lineno
        end_line = node.end_lineno or start_line

        if end_line - start_line + 1 < self.min_chunk_lines:
            return None

        content = "\n".join(lines[start_line - 1 : end_line])
        docstring = ast.get_docstring(node)

        # Get function signature info
        args = [arg.arg for arg in node.args.args]
        is_async = isinstance(node, ast.AsyncFunctionDef)

        return Chunk(
            content=content,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            chunk_type="function",
            symbol_name=node.name,
            symbol_type="async_function" if is_async else "function",
            docstring=docstring,
            language="python",
            metadata={
                "args": args,
                "decorators": [self._decorator_name(d) for d in node.decorator_list],
            },
        )

    def _extract_class(
        self,
        node: ast.ClassDef,
        lines: list[str],
        file_path: str,
    ) -> list[Chunk]:
        """Extract a class and its methods as chunks."""
        chunks = []
        start_line = node.lineno
        end_line = node.end_lineno or start_line

        # Get class docstring and header
        docstring = ast.get_docstring(node)
        bases = [self._node_name(base) for base in node.bases]

        # Create chunk for class definition (header + docstring)
        class_header_end = start_line
        for child in node.body:
            if isinstance(child, ast.Expr) and isinstance(child.value, ast.Constant):
                class_header_end = child.end_lineno or child.lineno
                break
            class_header_end = child.lineno - 1
            break

        header_content = "\n".join(lines[start_line - 1 : class_header_end])
        chunks.append(
            Chunk(
                content=header_content,
                file_path=file_path,
                start_line=start_line,
                end_line=class_header_end,
                chunk_type="class",
                symbol_name=node.name,
                symbol_type="class",
                docstring=docstring,
                language="python",
                metadata={
                    "bases": bases,
                    "decorators": [self._decorator_name(d) for d in node.decorator_list],
                },
            )
        )

        # Extract methods
        for child in node.body:
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                method_chunk = self._extract_function(child, lines, file_path)
                if method_chunk:
                    method_chunk.chunk_type = "method"
                    method_chunk.symbol_type = "method"
                    method_chunk.metadata["class_name"] = node.name
                    chunks.append(method_chunk)

        return chunks

    def _decorator_name(self, node: ast.expr) -> str:
        """Get decorator name from node."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._node_name(node.value)}.{node.attr}"
        elif isinstance(node, ast.Call):
            return self._decorator_name(node.func)
        return ""

    def _node_name(self, node: ast.expr) -> str:
        """Get name from node."""
        if isinstance(node, ast.Name):
            return node.id
        elif isinstance(node, ast.Attribute):
            return f"{self._node_name(node.value)}.{node.attr}"
        return ""

    def _count_docstring_lines(self, docstring: str) -> int:
        """Count lines in docstring including quotes."""
        return docstring.count("\n") + 3  # Add lines for triple quotes


class Chunker:
    """Main chunker that delegates to appropriate strategy."""

    def __init__(self):
        """Initialize the chunker with strategies."""
        self.python_chunker = PythonASTChunker()
        self.text_chunker = TextChunker()

    def chunk_file(self, content: str, file_path: str) -> list[Chunk]:
        """Chunk a file using the appropriate strategy.

        Args:
            content: File content
            file_path: Relative file path

        Returns:
            List of chunks
        """
        ext = Path(file_path).suffix.lower()

        if ext == ".py":
            chunks = self.python_chunker.chunk(content, file_path)
        else:
            chunks = self.text_chunker.chunk(content, file_path)

        # Ensure file_path is set on all chunks
        for chunk in chunks:
            if not chunk.file_path:
                chunk.file_path = file_path

        logger.debug(
            "file_chunked",
            file_path=file_path,
            num_chunks=len(chunks),
        )

        return chunks

    def chunk_files(
        self, files: list[tuple[Path, str]], repo_path: Path
    ) -> list[Chunk]:
        """Chunk multiple files.

        Args:
            files: List of (file_path, content) tuples
            repo_path: Repository root path for relative paths

        Returns:
            List of all chunks
        """
        all_chunks = []

        for file_path, content in files:
            try:
                rel_path = str(file_path.relative_to(repo_path))
            except ValueError:
                rel_path = str(file_path)

            chunks = self.chunk_file(content, rel_path)
            all_chunks.extend(chunks)

        logger.info(
            "files_chunked",
            num_files=len(files),
            total_chunks=len(all_chunks),
        )

        return all_chunks
