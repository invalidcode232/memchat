from __future__ import annotations

import shutil
from pathlib import Path

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc

from memchat.azure_client import AzureClient
from memchat.config import Settings


class ConversationGraph:
    """LightRAG-backed conversation memory with incremental inserts."""

    def __init__(self, settings: Settings, azure: AzureClient) -> None:
        self.settings = settings
        self.azure = azure
        self._rag: LightRAG | None = None

    @property
    def working_dir(self) -> Path:
        return self.settings.conversation_dir

    async def initialize(self) -> None:
        self.working_dir.mkdir(parents=True, exist_ok=True)
        rag = LightRAG(
            working_dir=str(self.working_dir),
            llm_model_func=self.azure.lightrag_llm,
            embedding_func=EmbeddingFunc(
                embedding_dim=self.settings.azure_embedding_dim,
                max_token_size=8192,
                func=self.azure.lightrag_embed,
            ),
        )
        await rag.initialize_storages()
        self._rag = rag

    def _require_rag(self) -> LightRAG:
        if self._rag is None:
            raise RuntimeError("ConversationGraph is not initialized")
        return self._rag

    async def retrieve(self, query: str, *, mode: str = "hybrid") -> str:
        rag = self._require_rag()
        result = await rag.aquery(
            query,
            param=QueryParam(mode=mode, only_need_context=True),
        )
        if result is None:
            return ""
        text = str(result).strip()
        # LightRAG returns a placeholder string when the graph is empty.
        if not text or "[no-context]" in text.lower():
            return ""
        if text.lower().startswith("sorry, i'm not able to provide an answer"):
            return ""
        return text
    async def insert_turn(self, user_message: str, assistant_reply: str) -> None:
        rag = self._require_rag()
        document = f"User: {user_message.strip()}\nAssistant: {assistant_reply.strip()}"
        await rag.ainsert(document)

    async def finalize(self) -> None:
        rag = self._rag
        if rag is None:
            return
        if hasattr(rag, "finalize_storages"):
            await rag.finalize_storages()
        self._rag = None

    def reset(self) -> None:
        """Wipe local LightRAG storage. Call after finalize()."""
        if self.working_dir.exists():
            shutil.rmtree(self.working_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)
        self._rag = None
