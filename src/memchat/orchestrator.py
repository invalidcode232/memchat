from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from memchat.azure_client import AzureClient
from memchat.config import Settings
from memchat.conversation_graph import ConversationGraph
from memchat.persona_graph import PersonaGraph
from memchat.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    REPLY_SYSTEM_PROMPT,
    build_extraction_user_prompt,
    build_reply_user_prompt,
)


@dataclass
class TurnResult:
    reply: str
    conversation_context: str
    persona_facts_used: str
    persona_updates: list[str] = field(default_factory=list)


class ChatOrchestrator:
    def __init__(
        self,
        settings: Settings,
        azure: AzureClient,
        conversation: ConversationGraph,
        persona: PersonaGraph,
    ) -> None:
        self.settings = settings
        self.azure = azure
        self.conversation = conversation
        self.persona = persona
        self.history: list[dict[str, str]] = []

    def _recent_history_text(self) -> str:
        if not self.history:
            return ""
        window = self.history[-(self.settings.history_turns * 2) :]
        return "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in window)

    async def handle_turn(self, user_message: str) -> TurnResult:
        user_message = user_message.strip()
        if not user_message:
            raise ValueError("Empty message")

        persona_facts = await self.persona.retrieve(user_message)
        persona_text = self.persona.format_facts(persona_facts)

        try:
            conversation_context = await self.conversation.retrieve(user_message)
        except Exception:
            # Empty index / first turns can fail depending on LightRAG version.
            conversation_context = ""

        reply_prompt = build_reply_user_prompt(
            persona_facts=persona_text,
            conversation_context=conversation_context,
            recent_history=self._recent_history_text(),
            user_message=user_message,
        )
        reply = await self.azure.chat(
            [
                {"role": "system", "content": REPLY_SYSTEM_PROMPT},
                {"role": "user", "content": reply_prompt},
            ],
            temperature=0.7,
        )
        if not reply:
            reply = "I'm here, but I couldn't generate a response just now."

        updates = await self._extract_and_apply_persona(user_message, reply)

        try:
            await self.conversation.insert_turn(user_message, reply)
        except Exception as exc:
            # Surface insert failures without killing the chat loop.
            updates.append(f"(conversation graph update failed: {exc})")

        self.history.append({"role": "user", "content": user_message})
        self.history.append({"role": "assistant", "content": reply})

        return TurnResult(
            reply=reply,
            conversation_context=conversation_context,
            persona_facts_used=persona_text,
            persona_updates=updates,
        )

    async def _extract_and_apply_persona(
        self, user_message: str, assistant_reply: str
    ) -> list[str]:
        extraction_prompt = build_extraction_user_prompt(
            existing_persona=self.persona.format_facts(),
            user_message=user_message,
            assistant_reply=assistant_reply,
        )
        raw = await self.azure.chat(
            [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": extraction_prompt},
            ],
            temperature=0,
            response_format={"type": "json_object"},
        )
        data = _parse_json_object(raw)
        upserts = data.get("persona_upserts") or []
        deletes = data.get("persona_deletes") or []

        notes: list[str] = []
        if isinstance(deletes, list) and deletes:
            await self.persona.delete_facts([str(x) for x in deletes])
            notes.extend(f"deleted:{item}" for item in deletes)

        if isinstance(upserts, list) and upserts:
            changed = await self.persona.upsert_facts(
                [item for item in upserts if isinstance(item, dict)]
            )
            notes.extend(f"upserted:{fact.id}" for fact in changed)

        return notes


def _parse_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            data = json.loads(match.group(0))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}
