from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(
            f"Missing required environment variable {name}. "
            "Copy .env.example to .env and fill in your Azure settings."
        )
    return value


@dataclass(frozen=True)
class Settings:
    azure_api_key: str
    azure_endpoint: str
    azure_api_version: str
    azure_deployment: str
    azure_embedding_deployment: str
    azure_embedding_api_version: str
    azure_embedding_dim: int
    data_dir: Path
    conversation_dir: Path
    persona_path: Path
    persona_top_k: int
    history_turns: int


def load_settings(env_file: str | Path | None = None) -> Settings:
    load_dotenv(env_file)

    # Validate core credentials first for clearer startup errors.
    azure_api_key = _require("AZURE_OPENAI_API_KEY")
    azure_endpoint = _require("AZURE_OPENAI_ENDPOINT")
    azure_api_version = _require("AZURE_OPENAI_API_VERSION")
    azure_embedding_deployment = _require("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

    data_dir = Path(os.getenv("MEMCHAT_DATA_DIR", ".memchat")).expanduser().resolve()
    embedding_api_version = (
        os.getenv("AZURE_OPENAI_EMBEDDING_API_VERSION", "").strip() or azure_api_version
    )
    embedding_dim = int(os.getenv("AZURE_OPENAI_EMBEDDING_DIM", "1536"))

    return Settings(
        azure_api_key=azure_api_key,
        azure_endpoint=azure_endpoint,
        azure_api_version=azure_api_version,
        azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini").strip(),
        azure_embedding_deployment=azure_embedding_deployment,
        azure_embedding_api_version=embedding_api_version,
        azure_embedding_dim=embedding_dim,
        data_dir=data_dir,
        conversation_dir=data_dir / "conversation",
        persona_path=data_dir / "persona.json",
        persona_top_k=int(os.getenv("MEMCHAT_PERSONA_TOP_K", "5")),
        history_turns=int(os.getenv("MEMCHAT_HISTORY_TURNS", "6")),
    )
