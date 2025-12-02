"""Multi-provider LLM client."""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from src.core.config import settings
from src.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LLMResponse:
    """LLM response container."""

    content: str
    provider: str
    model: str
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    latency_ms: int = 0


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate a response from the LLM.

        Args:
            messages: List of message dicts with role and content
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            LLMResponse object
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Get provider name."""
        pass


class GroqProvider(BaseLLMProvider):
    """Groq API provider for Llama models."""

    BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
    MODEL = "llama-3.3-70b-versatile"  # Updated to latest available model

    def __init__(self, api_key: Optional[str] = None):
        """Initialize Groq provider.

        Args:
            api_key: Groq API key (defaults to settings)
        """
        self.api_key = api_key or settings.groq_api_key
        if not self.api_key:
            raise ValueError("Groq API key not configured")

    @property
    def provider_name(self) -> str:
        return "groq"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate response using Groq API."""
        start_time = time.time()

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                self.BASE_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.MODEL,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            if response.status_code >= 400:
                error_body = response.text
                logger.error("groq_api_error", status=response.status_code, body=error_body)
                response.raise_for_status()
            data = response.json()

        latency_ms = int((time.time() - start_time) * 1000)

        return LLMResponse(
            content=data["choices"][0]["message"]["content"],
            provider=self.provider_name,
            model=self.MODEL,
            input_tokens=data.get("usage", {}).get("prompt_tokens"),
            output_tokens=data.get("usage", {}).get("completion_tokens"),
            latency_ms=latency_ms,
        )


class HuggingFaceProvider(BaseLLMProvider):
    """HuggingFace Inference API provider."""

    BASE_URL = "https://api-inference.huggingface.co/models"
    MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"

    def __init__(self, api_key: Optional[str] = None):
        """Initialize HuggingFace provider.

        Args:
            api_key: HuggingFace API token (defaults to settings)
        """
        self.api_key = api_key or settings.hf_api_token
        if not self.api_key:
            raise ValueError("HuggingFace API token not configured")

    @property
    def provider_name(self) -> str:
        return "huggingface"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate response using HuggingFace Inference API."""
        start_time = time.time()

        # Format messages for HF
        prompt = self._format_messages(messages)

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{self.BASE_URL}/{self.MODEL}",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "inputs": prompt,
                    "parameters": {
                        "temperature": max(temperature, 0.01),
                        "max_new_tokens": max_tokens,
                        "return_full_text": False,
                    },
                },
            )
            response.raise_for_status()
            data = response.json()

        latency_ms = int((time.time() - start_time) * 1000)

        # Extract generated text
        if isinstance(data, list) and len(data) > 0:
            content = data[0].get("generated_text", "")
        else:
            content = str(data)

        return LLMResponse(
            content=content,
            provider=self.provider_name,
            model=self.MODEL,
            latency_ms=latency_ms,
        )

    def _format_messages(self, messages: list[dict[str, str]]) -> str:
        """Format messages for HuggingFace chat format."""
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"<|system|>\n{content}</s>")
            elif role == "user":
                parts.append(f"<|user|>\n{content}</s>")
            elif role == "assistant":
                parts.append(f"<|assistant|>\n{content}</s>")
        parts.append("<|assistant|>\n")
        return "\n".join(parts)


class TogetherProvider(BaseLLMProvider):
    """Together AI provider."""

    BASE_URL = "https://api.together.xyz/v1/chat/completions"
    MODEL = "meta-llama/Llama-3-70b-chat-hf"

    def __init__(self, api_key: Optional[str] = None):
        """Initialize Together provider.

        Args:
            api_key: Together API key (defaults to settings)
        """
        self.api_key = api_key or settings.together_api_key
        if not self.api_key:
            raise ValueError("Together API key not configured")

    @property
    def provider_name(self) -> str:
        return "together"

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    )
    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate response using Together API."""
        start_time = time.time()

        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                self.BASE_URL,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.MODEL,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
            )
            response.raise_for_status()
            data = response.json()

        latency_ms = int((time.time() - start_time) * 1000)

        return LLMResponse(
            content=data["choices"][0]["message"]["content"],
            provider=self.provider_name,
            model=self.MODEL,
            input_tokens=data.get("usage", {}).get("prompt_tokens"),
            output_tokens=data.get("usage", {}).get("completion_tokens"),
            latency_ms=latency_ms,
        )


class LLMClient:
    """Multi-provider LLM client with fallback support."""

    PROVIDERS = {
        "groq": GroqProvider,
        "hf": HuggingFaceProvider,
        "together": TogetherProvider,
    }

    def __init__(self, provider: Optional[str] = None):
        """Initialize LLM client.

        Args:
            provider: Provider name (defaults to settings.llm_provider)
        """
        self.provider_name = provider or settings.llm_provider
        self._provider: Optional[BaseLLMProvider] = None

    @property
    def provider(self) -> BaseLLMProvider:
        """Get or create provider instance."""
        if self._provider is None:
            provider_class = self.PROVIDERS.get(self.provider_name)
            if not provider_class:
                raise ValueError(f"Unknown provider: {self.provider_name}")
            self._provider = provider_class()
        return self._provider

    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate a response.

        Args:
            messages: List of message dicts
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            LLMResponse object
        """
        logger.info(
            "generating_response",
            provider=self.provider_name,
            num_messages=len(messages),
        )

        try:
            response = await self.provider.generate(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            logger.info(
                "response_generated",
                provider=response.provider,
                model=response.model,
                latency_ms=response.latency_ms,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )
            return response

        except Exception as e:
            logger.error(
                "generation_failed",
                provider=self.provider_name,
                error=str(e),
            )
            raise

    async def generate_with_fallback(
        self,
        messages: list[dict[str, str]],
        fallback_providers: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> LLMResponse:
        """Generate with fallback to other providers.

        Args:
            messages: List of message dicts
            fallback_providers: Ordered list of fallback providers
            **kwargs: Additional arguments for generate

        Returns:
            LLMResponse object
        """
        providers = [self.provider_name] + (fallback_providers or [])

        last_error = None
        for provider_name in providers:
            try:
                client = LLMClient(provider=provider_name)
                return await client.generate(messages, **kwargs)
            except Exception as e:
                logger.warning(
                    "provider_failed",
                    provider=provider_name,
                    error=str(e),
                )
                last_error = e

        raise RuntimeError(f"All providers failed: {last_error}")
