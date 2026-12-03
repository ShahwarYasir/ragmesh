"""Environment-driven settings — single source of truth for provider/model/paths."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAGMESH_", env_file=".env", extra="ignore")

    llm_provider: str = "anthropic"
    llm_model: str = "claude-sonnet-4-5-20250929"
    llm_max_tokens: int = 1500

    mcp_server_url: str = "http://localhost:8000/mcp"

    faiss_index_dir: Path = Path("data/faiss_index")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_k: int = 4
    retrieval_mode: Literal["vector", "bm25", "hybrid"] = "hybrid"

    # Optional Langfuse tracing: on only when both keys are set (standard LANGFUSE_* env vars).
    langfuse_public_key: str = Field(default="", validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = Field(default="", validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com", validation_alias="LANGFUSE_HOST"
    )


settings = Settings()