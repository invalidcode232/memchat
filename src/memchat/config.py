from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

EmbeddingProvider = Literal["azure", "ollama"]


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"Missing required environment variable {name}. "
            "Copy .env.example to .env and fill in your settings."
        )
    return value


@dataclass(frozen=True)
class Settings:
    azure_api_key: str
    azure_endpoint: str
    azure_api_version: str
    azure_deployment: str
    embedding_provider: EmbeddingProvider
    embedding_dim: int
    azure_embedding_deployment: str | None
    azure_embedding_api_version: str | None
    ollama_base_url: str
    ollama_embedding_model: str
    data_dir: Path
    conversation_dir: Path
    persona_path: Path
    persona_top_k: int
    history_turns: int

    # Back-compat alias used by older call sites / mental model.
    @property
    def azure_embedding_dim(self) -> int:
        return self.embedding_dim


def load_settings(env_file: str | Path | None = None) -> Settings:
    # Explicit --env-file should win over ambient/empty process env vars.
    if env_file is not None:
        load_dotenv(env_file, override=True)
    else:
        load_dotenv()

    provider_raw = os.getenv("MEMCHAT_EMBEDDING_PROVIDER", "azure").strip().lower()
    if provider_raw not in {"azure", "ollama"}:
        raise ValueError(
            "MEMCHAT_EMBEDDING_PROVIDER must be 'azure' or 'ollama' "
            f"(got {provider_raw!r})"
        )
    embedding_provider: EmbeddingProvider = provider_raw  # type: ignore[assignment]

    # Chat always uses Azure for this prototype.
    azure_api_key = _require("AZURE_OPENAI_API_KEY")
    azure_endpoint = _require("AZURE_OPENAI_ENDPOINT")
    azure_api_version = _require("AZURE_OPENAI_API_VERSION")

    azure_embedding_deployment: str | None = None
    azure_embedding_api_version: str | None = None
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
    ollama_embedding_model = os.getenv(
        "OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"
    ).strip()

    if embedding_provider == "azure":
        azure_embedding_deployment = _require("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        azure_embedding_api_version = (
            os.getenv("AZURE_OPENAI_EMBEDDING_API_VERSION", "").strip()
            or azure_api_version
        )
        embedding_dim = int(
            os.getenv("AZURE_OPENAI_EMBEDDING_DIM")
            or os.getenv("MEMCHAT_EMBEDDING_DIM")
            or "1536"
        )
    else:
        embedding_dim = int(
            os.getenv("OLLAMA_EMBEDDING_DIM")
            or os.getenv("MEMCHAT_EMBEDDING_DIM")
            or "768"
        )
        if not ollama_embedding_model:
            raise ValueError("OLLAMA_EMBEDDING_MODEL is required when using ollama embeddings")

    data_dir = Path(os.getenv("MEMCHAT_DATA_DIR", ".memchat")).expanduser().resolve()

    return Settings(
        azure_api_key=azure_api_key,
        azure_endpoint=azure_endpoint,
        azure_api_version=azure_api_version,
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini").strip(),
        embedding_provider=embedding_provider,
        embedding_dim=embedding_dim,
        azure_embedding_deployment=azure_embedding_deployment,
        azure_embedding_api_version=azure_embedding_api_version,
        ollama_base_url=ollama_base_url.rstrip("/"),
        ollama_embedding_model=ollama_embedding_model,
        data_dir=data_dir,
        conversation_dir=data_dir / "conversation",
        persona_path=data_dir / "persona.json",
        persona_top_k=int(os.getenv("MEMCHAT_PERSONA_TOP_K", "5")),
        history_turns=int(os.getenv("MEMCHAT_HISTORY_TURNS", "6")),
    )
