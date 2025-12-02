"""Chat service for repository Q&A."""

from dataclasses import dataclass
from typing import Any, Optional

from src.core.config import settings
from src.core.logging import get_logger
from src.llm.client import LLMClient, LLMResponse
from src.llm.prompts import PromptTemplates
from src.retrieval.retriever import Retriever
from src.storage.layout import StorageLayout

logger = get_logger(__name__)


@dataclass
class ChatResponse:
    """Chat response container."""

    answer: str
    sources: list[dict[str, Any]]
    usage: dict[str, Any]


class ChatService:
    """Service for chatting with repositories."""

    def __init__(
        self,
        retriever: Optional[Retriever] = None,
        llm_client: Optional[LLMClient] = None,
        storage: Optional[StorageLayout] = None,
    ):
        """Initialize chat service.

        Args:
            retriever: Retriever instance
            llm_client: LLM client instance
            storage: Storage layout instance
        """
        self.retriever = retriever or Retriever()
        self.llm_client = llm_client or LLMClient()
        self.storage = storage or StorageLayout()

    async def chat(
        self,
        repo_id: str,
        question: str,
        top_k: int = settings.default_top_k,
        use_mmr: bool = settings.use_mmr,
        max_context_chars: int = 8000,
    ) -> ChatResponse:
        """Chat with a repository.

        Args:
            repo_id: Repository identifier
            question: User's question
            top_k: Number of chunks to retrieve
            use_mmr: Use MMR for diversity
            max_context_chars: Maximum context characters

        Returns:
            ChatResponse with answer and sources
        """
        logger.info(
            "chat_request",
            repo_id=repo_id,
            question=question[:100],
            top_k=top_k,
        )

        # Verify repo exists
        if not self.storage.repo_exists(repo_id):
            raise ValueError(f"Repository not found: {repo_id}")

        # Retrieve relevant chunks
        results = self.retriever.retrieve(
            repo_id=repo_id,
            query=question,
            top_k=top_k,
            use_mmr=use_mmr,
        )

        if not results:
            return ChatResponse(
                answer="I couldn't find any relevant code to answer your question. "
                       "Try rephrasing your question or asking about different aspects of the codebase.",
                sources=[],
                usage={"provider": "none", "reason": "no_results"},
            )

        # Format context for LLM
        context = self.retriever.get_context_for_llm(results, max_chars=max_context_chars)

        # Generate answer
        messages = PromptTemplates.format_qa_messages(context, question)
        response = await self.llm_client.generate(messages)

        # Format sources
        sources = self.retriever.format_sources(results)

        logger.info(
            "chat_response",
            repo_id=repo_id,
            num_sources=len(sources),
            latency_ms=response.latency_ms,
        )

        return ChatResponse(
            answer=response.content,
            sources=sources,
            usage={
                "provider": response.provider,
                "model": response.model,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_ms": response.latency_ms,
            },
        )

    async def summarize(
        self,
        repo_id: str,
        top_k: int = 10,
    ) -> ChatResponse:
        """Generate a summary of a repository.

        Args:
            repo_id: Repository identifier
            top_k: Number of chunks to include

        Returns:
            ChatResponse with summary
        """
        logger.info("summarize_request", repo_id=repo_id)

        # Verify repo exists
        if not self.storage.repo_exists(repo_id):
            raise ValueError(f"Repository not found: {repo_id}")

        # Get diverse samples from the repo
        # Using a generic query to get representative chunks
        results = self.retriever.retrieve(
            repo_id=repo_id,
            query="main entry point function class module",
            top_k=top_k,
            use_mmr=True,
        )

        if not results:
            return ChatResponse(
                answer="Could not generate summary - no code found in repository.",
                sources=[],
                usage={"provider": "none", "reason": "no_results"},
            )

        # Format context
        context = self.retriever.get_context_for_llm(results, max_chars=10000)

        # Generate summary
        messages = PromptTemplates.format_summary_messages(context)
        response = await self.llm_client.generate(messages)

        sources = self.retriever.format_sources(results)

        return ChatResponse(
            answer=response.content,
            sources=sources,
            usage={
                "provider": response.provider,
                "model": response.model,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_ms": response.latency_ms,
            },
        )

    async def explain_file(
        self,
        repo_id: str,
        file_path: str,
    ) -> ChatResponse:
        """Explain a specific file.

        Args:
            repo_id: Repository identifier
            file_path: Relative file path

        Returns:
            ChatResponse with explanation
        """
        # Retrieve chunks from the specific file
        results = self.retriever.retrieve(
            repo_id=repo_id,
            query=f"file {file_path}",
            top_k=10,
            use_mmr=False,
        )

        # Filter to only chunks from the target file
        file_results = [r for r in results if r.get("file_path") == file_path]

        if not file_results:
            return ChatResponse(
                answer=f"Could not find content for file: {file_path}",
                sources=[],
                usage={"provider": "none", "reason": "file_not_found"},
            )

        context = self.retriever.get_context_for_llm(file_results, max_chars=10000)

        messages = PromptTemplates.format_qa_messages(
            context,
            f"Explain what this file ({file_path}) does, including its main purpose, "
            "key functions/classes, and how it fits into the larger codebase.",
        )

        response = await self.llm_client.generate(messages)
        sources = self.retriever.format_sources(file_results)

        return ChatResponse(
            answer=response.content,
            sources=sources,
            usage={
                "provider": response.provider,
                "model": response.model,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "latency_ms": response.latency_ms,
            },
        )
