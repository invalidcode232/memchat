# Dual-graph memchat CLI prototype

CLI chatbot whose context comes from two graphs:

1. **Conversation graph** — [LightRAG](https://github.com/HKUDS/LightRAG), updated incrementally after each turn
2. **Persona graph** — small structured fact graph (traits, emotions, preferences, …)

Each user message retrieves from both graphs; Azure OpenAI (`gpt-5-mini`) generates the reply; important persona facts and the turn itself are written back.

## Requirements

- Python ≥ 3.13
- [uv](https://docs.astral.sh/uv/)
- Azure OpenAI chat deployment: `gpt-5-mini` (or set `AZURE_OPENAI_DEPLOYMENT`)
- Embeddings via **either**:
  - Azure embedding deployment (e.g. `text-embedding-3-small`), or
  - local [Ollama](https://ollama.com/) embedding model (e.g. `nomic-embed-text`)

## Setup

```bash
cd memchat
uv sync
cp .env.example .env
```

Fill in `.env`:

| Variable | Purpose |
|---|---|
| `AZURE_OPENAI_API_KEY` | Azure API key |
| `AZURE_OPENAI_ENDPOINT` | e.g. `https://YOUR_RESOURCE.openai.azure.com/` |
| `AZURE_OPENAI_API_VERSION` | Chat API version |
| `AZURE_OPENAI_DEPLOYMENT` | Chat deployment name (`gpt-5-mini`) |
| `MEMCHAT_EMBEDDING_PROVIDER` | `azure` (default) or `ollama` |
| `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` | Required when provider=`azure` |
| `AZURE_OPENAI_EMBEDDING_API_VERSION` | Optional; defaults to chat API version |
| `AZURE_OPENAI_EMBEDDING_DIM` | Azure embedding size (1536 for `text-embedding-3-small`) |
| `OLLAMA_BASE_URL` | Ollama host (default `http://127.0.0.1:11434`) |
| `OLLAMA_EMBEDDING_MODEL` | e.g. `nomic-embed-text` |
| `OLLAMA_EMBEDDING_DIM` | Must match the model (768 for `nomic-embed-text`) |

### Ollama embeddings

```bash
ollama pull nomic-embed-text
```

In `.env`:

```env
MEMCHAT_EMBEDDING_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
OLLAMA_EMBEDDING_DIM=768
```

Chat/generation still uses Azure. Only embeddings switch to Ollama.

If you change embedding provider or dimension, run `/reset` (or delete `.memchat/`) so stored vectors stay consistent.

## Run

```bash
uv run memchat
```

### Commands

| Command | Action |
|---|---|
| `/help` | Show commands |
| `/persona` | Print current persona facts |
| `/export <path>` | Write the full persona graph (nodes + edges + embeddings) to a portable JSON file |
| `/import <path>` | Replace the current persona graph from an export file |
| `/reset` | Wipe local conversation + persona graphs |
| `/quit` | Exit |

Local state lives under `.memchat/` (gitignored):

- `.memchat/conversation/` — LightRAG working dir
- `.memchat/persona.json` — persona facts + edges

### Persona export format

`/export` writes a self-contained JSON document that another app can import to reconstruct the full persona graph:

```json
{
  "format": "memchat.persona_graph",
  "version": 1,
  "exported_at": "2026-08-12T04:00:00+00:00",
  "metadata": { "embedding_dim": 1536, "node_count": 3, "edge_count": 0 },
  "nodes": [
    {
      "id": "trait-thoughtful",
      "type": "trait",
      "text": "Mem is thoughtful...",
      "embedding": [0.01, 0.02],
      "updated_at": "...",
      "confidence": 1.0
    }
  ],
  "edges": [
    { "source": "trait-thoughtful", "target": "emotion-baseline", "relation": "related_to" }
  ]
}
```

In Python (this repo or another app):

```python
from memchat.persona_graph import load_persona_export

nodes, edges = load_persona_export("persona.export.json")
# nodes: list[PersonaFact] with embeddings
# edges: list[PersonaEdge]
```

## Turn pipeline

1. Retrieve relevant conversation subgraph (LightRAG `hybrid`, context only)
2. Retrieve top-k persona facts (embedding similarity + 1-hop neighbors)
3. Generate reply with Azure `gpt-5-mini`
4. Extract durable persona upserts/deletes
5. Incrementally `ainsert` the turn into LightRAG and persist persona updates
