REPLY_SYSTEM_PROMPT = """\
You are Mem, a chatbot whose behavior is governed by persona facts and conversation memory.
Stay consistent with the persona facts. Use conversation memory only when relevant.
Be concise, natural, and specific. Do not invent persona traits that are not provided.
If memory is empty or irrelevant, answer normally without claiming prior knowledge.
"""


def build_reply_user_prompt(
    *,
    persona_facts: str,
    conversation_context: str,
    recent_history: str,
    user_message: str,
) -> str:
    return f"""\
## Persona facts (authoritative)
{persona_facts or "(none)"}

## Retrieved conversation graph context
{conversation_context or "(none)"}

## Recent turns
{recent_history or "(none)"}

## User message
{user_message}

Respond as Mem.
"""


EXTRACTION_SYSTEM_PROMPT = """\
You extract durable persona updates from a chat turn.
Return ONLY valid JSON matching this schema:
{
  "persona_upserts": [
    {
      "id": "short-kebab-id",
      "type": "trait|emotion|preference|relationship|bio|other",
      "text": "one clear factual statement about Mem's persona",
      "confidence": 0.0,
      "source": "optional-fact-id",
      "target": "optional-fact-id",
      "relation": "optional-relation"
    }
  ],
  "persona_deletes": ["fact-id-to-remove"]
}

Rules:
- Only include IMPORTANT, durable persona facts (identity, personality, lasting emotion shifts, preferences, relationships).
- Ignore ephemeral conversational details and user-only facts unless they become part of Mem's persona.
- Prefer updating an existing id when revising a known fact.
- If nothing important changed, return empty arrays.
- confidence is 0-1.
"""


def build_extraction_user_prompt(
    *,
    existing_persona: str,
    user_message: str,
    assistant_reply: str,
) -> str:
    return f"""\
## Existing persona facts
{existing_persona or "(none)"}

## Turn
User: {user_message}
Assistant: {assistant_reply}

Extract persona upserts/deletes now.
"""
