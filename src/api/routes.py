"""FastAPI routes for the API."""

from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from src.core.config import settings
from src.core.logging import get_logger
from src.services.chat_service import ChatService
from src.services.ingest_service import IngestService

from .schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    FileContentResponse,
    FileEntry,
    FileListResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    RepoInfo,
    RepoListResponse,
    Source,
    Usage,
)

logger = get_logger(__name__)

# Create router
router = APIRouter()

# Service instances (created once)
ingest_service = IngestService()
chat_service = ChatService()


@router.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
)
async def health_check() -> HealthResponse:
    """Check API health status."""
    from src import __version__

    return HealthResponse(status="ok", version=__version__)


@router.get(
    "/repos",
    response_model=RepoListResponse,
    tags=["Repositories"],
    summary="List repositories",
)
async def list_repos() -> RepoListResponse:
    """List all ingested repositories."""
    repos = ingest_service.list_repos()
    repo_infos = []

    for repo in repos:
        try:
            repo_infos.append(
                RepoInfo(
                    repo_id=repo.get("repo_id", ""),
                    repo_url=repo.get("repo_url", ""),
                    ref=repo.get("ref", "default"),
                    files_processed=repo.get("files_processed", 0),
                    chunks_created=repo.get("chunks_created", 0),
                    ingested_at=repo.get("ingested_at", ""),
                )
            )
        except Exception:
            continue

    return RepoListResponse(repos=repo_infos, total=len(repo_infos))


@router.post(
    "/repos/ingest",
    response_model=IngestResponse,
    tags=["Repositories"],
    summary="Ingest a repository",
    responses={400: {"model": ErrorResponse}},
)
async def ingest_repo(request: IngestRequest) -> IngestResponse:
    """Ingest a GitHub repository for querying."""
    logger.info("ingest_request", url=request.repo_url)

    result = await ingest_service.ingest(
        repo_url=request.repo_url,
        ref=request.ref,
        include=request.include,
        exclude=request.exclude,
        max_files=request.max_files,
        max_mb=request.max_mb,
    )

    if result.status == "error":
        raise HTTPException(status_code=400, detail=result.message)

    return IngestResponse(
        repo_id=result.repo_id,
        status=result.status,
        message=result.message,
        stats=result.stats,
    )


@router.delete(
    "/repos/{repo_id}",
    tags=["Repositories"],
    summary="Delete a repository",
    responses={404: {"model": ErrorResponse}},
)
async def delete_repo(repo_id: str) -> dict:
    """Delete an ingested repository."""
    deleted = ingest_service.delete_repo(repo_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Repository not found")
    return {"message": "Repository deleted", "repo_id": repo_id}


@router.get(
    "/repos/{repo_id}",
    response_model=RepoInfo,
    tags=["Repositories"],
    summary="Get repository info",
    responses={404: {"model": ErrorResponse}},
)
async def get_repo(repo_id: str) -> RepoInfo:
    """Get information about an ingested repository."""
    repo = ingest_service.get_repo(repo_id)
    if not repo:
        raise HTTPException(status_code=404, detail="Repository not found")

    return RepoInfo(
        repo_id=repo.get("repo_id", ""),
        repo_url=repo.get("repo_url", ""),
        ref=repo.get("ref", "default"),
        files_processed=repo.get("files_processed", 0),
        chunks_created=repo.get("chunks_created", 0),
        ingested_at=repo.get("ingested_at", ""),
    )


@router.get(
    "/repos/{repo_id}/files",
    response_model=FileListResponse,
    tags=["Repositories"],
    summary="List repository files",
)
async def list_files(
    repo_id: str,
    path: str = Query("", description="Relative path within repository"),
) -> FileListResponse:
    """List files in a repository directory."""
    files = ingest_service.get_repo_files(repo_id, path)
    return FileListResponse(
        files=[
            FileEntry(
                name=f["name"],
                path=f["path"],
                type=f["type"],
                size=f.get("size"),
            )
            for f in files
        ],
        path=path,
    )


@router.get(
    "/repos/{repo_id}/files/content",
    response_model=FileContentResponse,
    tags=["Repositories"],
    summary="Get file content",
    responses={404: {"model": ErrorResponse}},
)
async def get_file_content(
    repo_id: str,
    path: str = Query(..., description="Relative file path"),
) -> FileContentResponse:
    """Get content of a file in the repository."""
    content = ingest_service.read_file(repo_id, path)
    if content is None:
        raise HTTPException(status_code=404, detail="File not found or too large")

    return FileContentResponse(
        path=path,
        content=content,
        size=len(content),
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Chat with repository",
    responses={
        400: {"model": ErrorResponse},
        404: {"model": ErrorResponse},
    },
)
async def chat(request: ChatRequest) -> ChatResponse:
    """Ask a question about a repository's code."""
    logger.info(
        "chat_request",
        repo_id=request.repo_id,
        question=request.question[:100],
    )

    try:
        result = await chat_service.chat(
            repo_id=request.repo_id,
            question=request.question,
            top_k=request.top_k or settings.default_top_k,
            use_mmr=request.use_mmr if request.use_mmr is not None else settings.use_mmr,
            max_context_chars=request.max_context_chars or 8000,
        )

        return ChatResponse(
            answer=result.answer,
            sources=[
                Source(
                    path=s.get("path", ""),
                    symbol=s.get("symbol"),
                    start_line=s.get("start_line"),
                    end_line=s.get("end_line"),
                    score=s.get("score", 0),
                    chunk_type=s.get("chunk_type"),
                )
                for s in result.sources
            ],
            usage=Usage(
                provider=result.usage.get("provider", "unknown"),
                model=result.usage.get("model"),
                input_tokens=result.usage.get("input_tokens"),
                output_tokens=result.usage.get("output_tokens"),
                latency_ms=result.usage.get("latency_ms"),
            ),
        )

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("chat_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


@router.post(
    "/repos/{repo_id}/summarize",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Summarize repository",
    responses={404: {"model": ErrorResponse}},
)
async def summarize_repo(repo_id: str) -> ChatResponse:
    """Generate a summary of the repository."""
    try:
        result = await chat_service.summarize(repo_id)

        return ChatResponse(
            answer=result.answer,
            sources=[
                Source(
                    path=s.get("path", ""),
                    symbol=s.get("symbol"),
                    start_line=s.get("start_line"),
                    end_line=s.get("end_line"),
                    score=s.get("score", 0),
                    chunk_type=s.get("chunk_type"),
                )
                for s in result.sources
            ],
            usage=Usage(
                provider=result.usage.get("provider", "unknown"),
                model=result.usage.get("model"),
                input_tokens=result.usage.get("input_tokens"),
                output_tokens=result.usage.get("output_tokens"),
                latency_ms=result.usage.get("latency_ms"),
            ),
        )

    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
