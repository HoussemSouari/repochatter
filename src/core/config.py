"""Application configuration using pydantic-settings."""

from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM Provider
    llm_provider: Literal["groq", "hf", "together"] = "groq"
    groq_api_key: str = ""
    hf_api_token: str = ""
    together_api_key: str = ""

    # Embedding Model
    embedding_model: str = "intfloat/e5-small-v2"

    # Ingestion Limits
    max_files: int = 300
    max_mb: int = 50
    chunk_size: int = 1400
    chunk_overlap: int = 200

    # Retrieval Settings
    default_top_k: int = 8
    use_mmr: bool = True

    # API Settings
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_url: str = "http://localhost:8000"

    # Logging
    log_level: str = "INFO"

    # Data directory
    data_dir: str = "./data"

    def get_llm_api_key(self) -> str:
        """Get the API key for the configured LLM provider."""
        if self.llm_provider == "groq":
            return self.groq_api_key
        elif self.llm_provider == "hf":
            return self.hf_api_token
        elif self.llm_provider == "together":
            return self.together_api_key
        return ""


# Global settings instance
settings = Settings()
