"""Pydantic schemas for API requests and responses."""

from typing import Any, Optional

from pydantic import BaseModel, Field, HttpUrl, field_validator


class IngestRequest(BaseModel):
    """Request schema for repository ingestion."""

    repo_url: str = Field(
        ...,
        description="GitHub repository URL",
        examples=["https://github.com/owner/repo"],
    )
    ref: Optional[str] = Field(
        None,
        description="Branch, tag, or commit ref",
        examples=["main", "v1.0.0"],
    )
    include: Optional[list[str]] = Field(
        None,
        description="Glob patterns to include",
        examples=[["*.py", "*.md"]],
    )
    exclude: Optional[list[str]] = Field(
        None,
        description="Glob patterns to exclude",
        examples=[["tests/*", "docs/*"]],
    )
    max_files: Optional[int] = Field(
        None,
        ge=1,
        le=1000,
        description="Maximum number of files to process",
    )
    max_mb: Optional[int] = Field(
        None,
        ge=1,
        le=200,
        description="Maximum total size in MB",
    )

    @field_validator("repo_url")
    @classmethod
    def validate_github_url(cls, v: str) -> str:
        """Validate that URL is a GitHub repository."""
        v = v.strip()
        if not v.startswith(("https://github.com/", "http://github.com/")):
            raise ValueError("Only GitHub repositories are supported")
        return v


class IngestResponse(BaseModel):
    """Response schema for repository ingestion."""

    repo_id: str = Field(..., description="Unique repository identifier")
    status: str = Field(..., description="Ingestion status")
    message: str = Field(..., description="Status message")
    stats: dict[str, Any] = Field(default_factory=dict, description="Ingestion statistics")


class ChatRequest(BaseModel):
    """Request schema for chat."""

    repo_id: str = Field(..., description="Repository identifier")
    question: str = Field(
        ...,
        min_length=3,
        max_length=2000,
        description="Question about the code",
    )
    top_k: Optional[int] = Field(
        None,
        ge=1,
        le=20,
        description="Number of code chunks to retrieve",
    )
    use_mmr: Optional[bool] = Field(
        None,
        description="Use MMR for result diversity",
    )
    max_context_chars: Optional[int] = Field(
        None,
        ge=1000,
        le=15000,
        description="Maximum context characters",
    )


class Source(BaseModel):
    """Source citation schema."""

    path: str = Field(..., description="File path")
    symbol: Optional[str] = Field(None, description="Symbol name (function/class)")
    start_line: Optional[int] = Field(None, description="Start line number")
    end_line: Optional[int] = Field(None, description="End line number")
    score: float = Field(..., description="Relevance score")
    chunk_type: Optional[str] = Field(None, description="Type of chunk")


class Usage(BaseModel):
    """LLM usage statistics."""

    provider: str = Field(..., description="LLM provider name")
    model: Optional[str] = Field(None, description="Model name")
    input_tokens: Optional[int] = Field(None, description="Input tokens used")
    output_tokens: Optional[int] = Field(None, description="Output tokens generated")
    latency_ms: Optional[int] = Field(None, description="Response latency in ms")


class ChatResponse(BaseModel):
    """Response schema for chat."""

    answer: str = Field(..., description="Generated answer")
    sources: list[Source] = Field(default_factory=list, description="Source citations")
    usage: Usage = Field(..., description="LLM usage statistics")


class RepoInfo(BaseModel):
    """Repository information schema."""

    repo_id: str = Field(..., description="Repository identifier")
    repo_url: str = Field(..., description="Original repository URL")
    ref: str = Field(..., description="Branch/tag/commit")
    files_processed: int = Field(..., description="Number of files processed")
    chunks_created: int = Field(..., description="Number of chunks created")
    ingested_at: str = Field(..., description="Ingestion timestamp")


class RepoListResponse(BaseModel):
    """Response schema for listing repositories."""

    repos: list[RepoInfo] = Field(default_factory=list, description="List of repositories")
    total: int = Field(..., description="Total count")


class FileEntry(BaseModel):
    """File or directory entry."""

    name: str = Field(..., description="File/directory name")
    path: str = Field(..., description="Relative path")
    type: str = Field(..., description="'file' or 'directory'")
    size: Optional[int] = Field(None, description="File size in bytes")


class FileListResponse(BaseModel):
    """Response schema for file listing."""

    files: list[FileEntry] = Field(default_factory=list, description="File entries")
    path: str = Field(..., description="Current path")


class FileContentResponse(BaseModel):
    """Response schema for file content."""

    path: str = Field(..., description="File path")
    content: str = Field(..., description="File content")
    size: int = Field(..., description="Content size")


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="ok", description="Health status")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Additional details")
