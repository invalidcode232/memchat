from __future__ import annotations

import argparse
import asyncio
import sys

from memchat.azure_client import AzureClient
from memchat.config import Settings, load_settings
from memchat.conversation_graph import ConversationGraph
from memchat.orchestrator import ChatOrchestrator
from memchat.persona_graph import PersonaGraph


BANNER = """\
memchat — dual-graph CLI
Commands: /quit  /persona  /export <path>  /import <path>  /reset  /help
"""


async def _build(
    settings: Settings,
) -> tuple[ChatOrchestrator, ConversationGraph, PersonaGraph, AzureClient]:
    azure = AzureClient(settings)
    conversation = ConversationGraph(settings, azure)
    persona = PersonaGraph(settings, azure)
    await conversation.initialize()
    await persona.load_or_seed()
    orchestrator = ChatOrchestrator(settings, azure, conversation, persona)
    return orchestrator, conversation, persona, azure


def _command_args(user_input: str) -> tuple[str, list[str]]:
    parts = user_input.split()
    command = parts[0].lower()
    return command, parts[1:]


async def run_repl(settings: Settings) -> int:
    print(BANNER)
    print(
        f"Embeddings: {settings.embedding_provider} "
        f"(dim={settings.embedding_dim}"
        + (
            f", model={settings.ollama_embedding_model}"
            if settings.embedding_provider == "ollama"
            else f", deployment={settings.azure_embedding_deployment}"
        )
        + ")"
    )
    orchestrator, conversation, persona, azure = await _build(settings)

    try:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break

            if not user_input:
                continue

            if user_input.startswith("/"):
                command, args = _command_args(user_input)
                if command in {"/quit", "/exit", "/q"}:
                    print("Bye.")
                    break
                if command == "/help":
                    print(
                        "Commands: /quit, /persona, /export <path>, "
                        "/import <path>, /reset, /help"
                    )
                    continue
                if command == "/persona":
                    print(persona.format_facts())
                    continue
                if command == "/export":
                    if not args:
                        print("Usage: /export <path>")
                        continue
                    try:
                        path = persona.export_to_file(args[0])
                    except Exception as exc:
                        print(f"[error] export failed: {exc}")
                        continue
                    print(
                        f"Exported persona graph "
                        f"({len(persona.facts)} nodes, {len(persona.edges)} edges) "
                        f"to {path}"
                    )
                    continue
                if command == "/import":
                    if not args:
                        print("Usage: /import <path>")
                        continue
                    try:
                        path = persona.import_from_file(args[0])
                    except Exception as exc:
                        print(f"[error] import failed: {exc}")
                        continue
                    print(
                        f"Imported persona graph "
                        f"({len(persona.facts)} nodes, {len(persona.edges)} edges) "
                        f"from {path}"
                    )
                    continue
                if command == "/reset":
                    await conversation.finalize()
                    conversation.reset()
                    persona.reset()
                    await conversation.initialize()
                    await persona.load_or_seed()
                    orchestrator.history.clear()
                    print("Reset conversation + persona graphs.")
                    continue
                print(f"Unknown command: {command}. Try /help")
                continue

            print("Assistant: ", end="", flush=True)
            try:
                result = await orchestrator.handle_turn(user_input)
            except Exception as exc:
                print(f"\n[error] {exc}")
                continue
            print(result.reply)
            if result.persona_updates:
                print(f"[persona] {', '.join(result.persona_updates)}")
    finally:
        await conversation.finalize()
        await azure.aclose()

    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Dual-graph memchat CLI")
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional path to a .env file (defaults to dotenv discovery)",
    )
    args = parser.parse_args(argv)

    try:
        settings = load_settings(args.env_file)
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    raise SystemExit(asyncio.run(run_repl(settings)))


if __name__ == "__main__":
    main()
