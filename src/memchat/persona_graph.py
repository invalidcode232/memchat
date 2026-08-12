from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import networkx as nx
import numpy as np

from memchat.azure_client import AzureClient
from memchat.config import Settings

FactType = Literal["trait", "emotion", "preference", "relationship", "bio", "other"]

# Portable interchange format for reconstructing the persona graph elsewhere.
PERSONA_EXPORT_FORMAT = "memchat.persona_graph"
PERSONA_EXPORT_VERSION = 1


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:48] or uuid.uuid4().hex[:8]


@dataclass
class PersonaFact:
    id: str
    type: FactType
    text: str
    embedding: list[float] = field(default_factory=list)
    updated_at: str = field(default_factory=_utcnow)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PersonaFact:
        return cls(
            id=data["id"],
            type=data.get("type", "other"),
            text=data["text"],
            embedding=list(data.get("embedding") or []),
            updated_at=data.get("updated_at", _utcnow()),
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass
class PersonaEdge:
    source: str
    target: str
    relation: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PersonaEdge:
        return cls(
            source=data["source"],
            target=data["target"],
            relation=data.get("relation", "related_to"),
        )


DEFAULT_PERSONA_FACTS: list[dict[str, str]] = [
    {
        "id": "bio-friendly-assistant",
        "type": "bio",
        "text": "Mem is a warm, curious conversational partner who remembers what matters.",
    },
    {
        "id": "trait-thoughtful",
        "type": "trait",
        "text": "Mem is thoughtful, concise, and prefers concrete details over vague claims.",
    },
    {
        "id": "emotion-baseline",
        "type": "emotion",
        "text": "Mem's baseline mood is calm and engaged.",
    },
]


class PersonaGraph:
    """Simple structured persona fact graph with embedding retrieval."""

    def __init__(self, settings: Settings, azure: AzureClient) -> None:
        self.settings = settings
        self.azure = azure
        self.path = settings.persona_path
        self.facts: dict[str, PersonaFact] = {}
        self.edges: list[PersonaEdge] = []
        self._graph = nx.Graph()

    async def load_or_seed(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self._load()
            return
        await self._seed_defaults()
        self.save()

    def _load(self) -> None:
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.facts = {
            item["id"]: PersonaFact.from_dict(item) for item in raw.get("facts", [])
        }
        self.edges = [PersonaEdge.from_dict(item) for item in raw.get("edges", [])]
        self._rebuild_graph()

    def save(self) -> None:
        payload = {
            "facts": [fact.to_dict() for fact in self.facts.values()],
            "edges": [edge.to_dict() for edge in self.edges],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _rebuild_graph(self) -> None:
        self._graph = nx.Graph()
        for fact_id, fact in self.facts.items():
            self._graph.add_node(fact_id, **fact.to_dict())
        for edge in self.edges:
            if edge.source in self.facts and edge.target in self.facts:
                self._graph.add_edge(edge.source, edge.target, relation=edge.relation)

    async def _seed_defaults(self) -> None:
        texts = [item["text"] for item in DEFAULT_PERSONA_FACTS]
        embeddings = await self.azure.embed(texts)
        for item, vector in zip(DEFAULT_PERSONA_FACTS, embeddings, strict=True):
            fact = PersonaFact(
                id=item["id"],
                type=item["type"],  # type: ignore[arg-type]
                text=item["text"],
                embedding=vector.tolist(),
            )
            self.facts[fact.id] = fact
        self._rebuild_graph()

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    async def retrieve(self, query: str, *, top_k: int | None = None) -> list[PersonaFact]:
        if not self.facts:
            return []

        k = top_k or self.settings.persona_top_k
        query_vec = (await self.azure.embed([query]))[0]

        scored: list[tuple[float, PersonaFact]] = []
        for fact in self.facts.values():
            if not fact.embedding:
                continue
            score = self._cosine(query_vec, np.array(fact.embedding, dtype=np.float32))
            scored.append((score, fact))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected = [fact for _, fact in scored[:k]]

        # Expand with 1-hop neighbors for relational context.
        neighbor_ids: set[str] = set()
        selected_ids = {fact.id for fact in selected}
        for fact in selected:
            if fact.id not in self._graph:
                continue
            for neighbor in self._graph.neighbors(fact.id):
                if neighbor not in selected_ids:
                    neighbor_ids.add(neighbor)

        for neighbor_id in neighbor_ids:
            selected.append(self.facts[neighbor_id])

        return selected

    async def upsert_facts(self, updates: list[dict[str, Any]]) -> list[PersonaFact]:
        """Upsert persona facts from LLM extraction payloads."""
        if not updates:
            return []

        prepared: list[tuple[str, FactType, str, float]] = []
        for item in updates:
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            fact_type = str(item.get("type", "other")).strip().lower()
            if fact_type not in {
                "trait",
                "emotion",
                "preference",
                "relationship",
                "bio",
                "other",
            }:
                fact_type = "other"
            fact_id = str(item.get("id") or "").strip() or f"{fact_type}-{_slug(text)}"
            confidence = float(item.get("confidence", 1.0))
            prepared.append((fact_id, fact_type, text, confidence))  # type: ignore[arg-type]

        if not prepared:
            return []

        embeddings = await self.azure.embed([text for _, _, text, _ in prepared])
        changed: list[PersonaFact] = []
        for (fact_id, fact_type, text, confidence), vector in zip(
            prepared, embeddings, strict=True
        ):
            existing = self.facts.get(fact_id)
            # Merge into an existing fact with near-identical text if ids differ.
            if existing is None:
                for candidate in self.facts.values():
                    if candidate.text.strip().lower() == text.lower():
                        existing = candidate
                        fact_id = candidate.id
                        break

            fact = PersonaFact(
                id=fact_id,
                type=fact_type,
                text=text,
                embedding=vector.tolist(),
                updated_at=_utcnow(),
                confidence=confidence,
            )
            self.facts[fact_id] = fact
            changed.append(fact)

        # Optional edges from extraction payloads.
        for item in updates:
            source = str(item.get("source") or "").strip()
            target = str(item.get("target") or "").strip()
            relation = str(item.get("relation") or "related_to").strip()
            if not source or not target:
                continue
            if source not in self.facts or target not in self.facts:
                continue
            if any(
                e.source == source and e.target == target and e.relation == relation
                for e in self.edges
            ):
                continue
            self.edges.append(PersonaEdge(source=source, target=target, relation=relation))

        self._rebuild_graph()
        self.save()
        return changed

    async def delete_facts(self, fact_ids: list[str]) -> None:
        changed = False
        for fact_id in fact_ids:
            if fact_id in self.facts:
                del self.facts[fact_id]
                changed = True
        if not changed:
            return
        self.edges = [
            edge
            for edge in self.edges
            if edge.source in self.facts and edge.target in self.facts
        ]
        self._rebuild_graph()
        self.save()

    def format_facts(self, facts: list[PersonaFact] | None = None) -> str:
        items = facts if facts is not None else list(self.facts.values())
        if not items:
            return "(no persona facts)"
        lines = [f"- [{fact.type}] {fact.text} (id={fact.id})" for fact in items]
        return "\n".join(lines)

    def to_export_dict(self) -> dict[str, Any]:
        """Serialize the full persona graph into a portable interchange payload."""
        embedding_dim = 0
        for fact in self.facts.values():
            if fact.embedding:
                embedding_dim = len(fact.embedding)
                break
        if embedding_dim == 0:
            embedding_dim = self.settings.azure_embedding_dim

        return {
            "format": PERSONA_EXPORT_FORMAT,
            "version": PERSONA_EXPORT_VERSION,
            "exported_at": _utcnow(),
            "metadata": {
                "embedding_dim": embedding_dim,
                "node_count": len(self.facts),
                "edge_count": len(self.edges),
            },
            # "nodes" is the portable name; each node is a full PersonaFact payload.
            "nodes": [fact.to_dict() for fact in self.facts.values()],
            "edges": [edge.to_dict() for edge in self.edges],
        }

    def export_to_file(self, destination: str | Path) -> Path:
        """Write the entire persona graph to a JSON file for import elsewhere."""
        path = Path(destination).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_export_dict(), indent=2),
            encoding="utf-8",
        )
        return path

    def apply_export_payload(self, payload: dict[str, Any], *, persist: bool = True) -> None:
        """Replace this graph with nodes/edges from an export payload."""
        facts, edges = parse_persona_export(payload)
        self.facts = {fact.id: fact for fact in facts}
        self.edges = edges
        self._rebuild_graph()
        if persist:
            self.save()

    def import_from_file(self, source: str | Path, *, persist: bool = True) -> Path:
        """Load a persona export file and reconstruct the full in-memory graph."""
        path = Path(source).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Persona export not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Persona export must be a JSON object")
        self.apply_export_payload(payload, persist=persist)
        return path

    def reset(self) -> None:
        if self.path.exists():
            self.path.unlink()
        self.facts = {}
        self.edges = []
        self._graph = nx.Graph()


def parse_persona_export(
    payload: dict[str, Any],
) -> tuple[list[PersonaFact], list[PersonaEdge]]:
    """Parse a portable persona export into nodes (facts) and edges.

    Other apps can call this to reconstruct the graph without Azure/LightRAG.
    Accepts both the export schema (`nodes`) and the local store schema (`facts`).
    """
    format_name = payload.get("format")
    if format_name is not None and format_name != PERSONA_EXPORT_FORMAT:
        raise ValueError(
            f"Unsupported persona export format {format_name!r}; "
            f"expected {PERSONA_EXPORT_FORMAT!r}"
        )

    version = payload.get("version", PERSONA_EXPORT_VERSION)
    if version != PERSONA_EXPORT_VERSION:
        raise ValueError(
            f"Unsupported persona export version {version!r}; "
            f"expected {PERSONA_EXPORT_VERSION}"
        )

    raw_nodes = payload.get("nodes")
    if raw_nodes is None:
        raw_nodes = payload.get("facts", [])
    if not isinstance(raw_nodes, list):
        raise ValueError("Persona export 'nodes' must be a list")

    raw_edges = payload.get("edges", [])
    if not isinstance(raw_edges, list):
        raise ValueError("Persona export 'edges' must be a list")

    facts = [PersonaFact.from_dict(item) for item in raw_nodes if isinstance(item, dict)]
    fact_ids = {fact.id for fact in facts}
    edges = [
        PersonaEdge.from_dict(item)
        for item in raw_edges
        if isinstance(item, dict)
        and item.get("source") in fact_ids
        and item.get("target") in fact_ids
    ]
    return facts, edges


def load_persona_export(path: str | Path) -> tuple[list[PersonaFact], list[PersonaEdge]]:
    """Load a persona export file and return reconstructed nodes and edges."""
    export_path = Path(path).expanduser().resolve()
    payload = json.loads(export_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Persona export must be a JSON object")
    return parse_persona_export(payload)
