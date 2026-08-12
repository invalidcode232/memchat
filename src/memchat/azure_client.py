from __future__ import annotations

from typing import Any

import httpx
import numpy as np
from openai import AsyncAzureOpenAI

from memchat.config import Settings


class AzureClient:
    """Azure chat + pluggable embeddings (Azure OpenAI or Ollama)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._chat = AsyncAzureOpenAI(
            api_key=settings.azure_api_key,
            api_version=settings.azure_api_version,
            azure_endpoint=settings.azure_endpoint,
        )
        self._embed: AsyncAzureOpenAI | None = None
        if settings.embedding_provider == "azure":
            if not settings.azure_embedding_deployment:
                raise ValueError("Azure embedding deployment is not configured")
            self._embed = AsyncAzureOpenAI(
                api_key=settings.azure_api_key,
                api_version=settings.azure_embedding_api_version
                or settings.azure_api_version,
                azure_endpoint=settings.azure_endpoint,
            )
        self._http = httpx.AsyncClient(timeout=120.0)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.7,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        kwargs: dict[str, Any] = {
            "model": self.settings.azure_deployment,
            "messages": messages,
            "temperature": temperature,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format

        try:
            completion = await self._chat.chat.completions.create(**kwargs)
        except Exception as exc:
            # Some Azure chat deployments (e.g. certain gpt-5 variants) reject temperature.
            message = str(exc).lower()
            if "temperature" in message and "temperature" in kwargs:
                kwargs.pop("temperature", None)
                completion = await self._chat.chat.completions.create(**kwargs)
            else:
                raise

        choice = completion.choices[0].message if completion.choices else None
        return (choice.content or "").strip() if choice else ""

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.settings.embedding_dim), dtype=np.float32)

        if self.settings.embedding_provider == "ollama":
            return await self._embed_ollama(texts)
        return await self._embed_azure(texts)

    async def _embed_azure(self, texts: list[str]) -> np.ndarray:
        if self._embed is None or not self.settings.azure_embedding_deployment:
            raise RuntimeError("Azure embedding client is not configured")

        response = await self._embed.embeddings.create(
            model=self.settings.azure_embedding_deployment,
            input=texts,
        )
        vectors = [item.embedding for item in response.data]
        return np.array(vectors, dtype=np.float32)

    async def _embed_ollama(self, texts: list[str]) -> np.ndarray:
        url = f"{self.settings.ollama_base_url}/api/embed"
        try:
            response = await self._http.post(
                url,
                json={
                    "model": self.settings.ollama_embedding_model,
                    "input": texts,
                },
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Ollama embedding request failed ({url}). "
                f"Is Ollama running and is model "
                f"{self.settings.ollama_embedding_model!r} pulled? ({exc})"
            ) from exc

        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or not embeddings:
            raise RuntimeError(
                "Ollama /api/embed returned no embeddings. "
                f"Response keys: {sorted(payload.keys())}"
            )

        matrix = np.array(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise RuntimeError(
                f"Unexpected Ollama embedding shape {matrix.shape}; expected 2D"
            )
        if matrix.shape[1] != self.settings.embedding_dim:
            raise RuntimeError(
                f"Ollama embedding dim is {matrix.shape[1]}, but "
                f"MEMCHAT/OLLAMA_EMBEDDING_DIM is {self.settings.embedding_dim}. "
                "Update OLLAMA_EMBEDDING_DIM (and reset graphs if switching dims)."
            )
        return matrix

    async def lightrag_llm(
        self,
        prompt: str,
        system_prompt: str | None = None,
        history_messages: list[dict[str, str]] | None = None,
        keyword_extraction: bool = False,
        **kwargs: Any,
    ) -> str:
        del keyword_extraction  # LightRAG passes this; Azure chat ignores it.
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        if history_messages:
            messages.extend(history_messages)
        messages.append({"role": "user", "content": prompt})

        temperature = float(kwargs.get("temperature", 0))
        return await self.chat(messages, temperature=temperature)

    async def lightrag_embed(self, texts: list[str]) -> np.ndarray:
        return await self.embed(texts)
