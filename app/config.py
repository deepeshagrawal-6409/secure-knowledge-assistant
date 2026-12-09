"""Application configuration and API key registry."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DOCS_DIR = str(
    Path(__file__).resolve().parents[2] / "C2 Level _ Assessment " / "sample_docs"
)
DEFAULT_BASE_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: Literal["anthropic", "openai", "ollama", "gemini", "mock"] = "anthropic"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-latest"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"

    docs_dir: str = DEFAULT_DOCS_DIR
    chroma_dir: str = str(DEFAULT_BASE_DIR / "data" / "chroma")
    audit_log_path: str = str(DEFAULT_BASE_DIR / "logs" / "audit.jsonl")

    chunk_mode: Literal["subsection", "chapter"] = "subsection"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    top_k_retrieve: int = 15
    top_n_rerank: int = 5

    # Standard uniform responses to prevent existence leaks
    standard_refusal: str = "I don't know."
    standard_not_found: str = "Document or section not found."


# Server-side API key registry: key -> {team, active}
# Never trust team identity from user prompts or request payloads.
API_KEYS: dict[str, dict[str, object]] = {
    "hr_key": {"team": "hr", "active": True},
    "finance_key": {"team": "finance", "active": True},
    "general_key": {"team": "general", "active": True},
    "revoked_key": {"team": "hr", "active": False},
}


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
