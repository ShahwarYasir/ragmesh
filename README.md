# ragmesh

[![CI](https://github.com/BaliDataMan/ragmesh/actions/workflows/ci.yml/badge.svg)](https://github.com/BaliDataMan/ragmesh/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/ragmesh.svg)](https://pypi.org/project/ragmesh/)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-informational)

Retrieval as a mesh of MCP services — an agentic RAG platform built on
LangGraph. A single ReAct-style agent talks to a real MCP retrieval server
over the network (not an in-process function call), backed by a local FAISS
vector store. Provider-agnostic (Anthropic / OpenAI / Bedrock).

The sample corpus is this repo's own documentation (`README.md` + `project-docs/adr/`)
— ask it how its own retrieval pipeline works.

## Architecture

```mermaid
flowchart LR
    User -->|POST /chat| API[FastAPI agent-api]
    API --> Agent[LangGraph agent using create_agent]
    Agent -->|MCP over streamable-http| MCP[FastMCP retrieval server]
    MCP --> FAISS[FAISS index of local embeddings]
    Docs[README and ADR docs] -->|embedded at image build time| FAISS
```

`agent-api` and `mcp-server` are separate containers on a Docker network — the
retrieval tool is a real network service, not a decorated Python function.
See `project-docs/architecture-rationale.md` for the full reasoning behind every
structural choice, and `project-docs/adr/` for the three closest judgment calls
(MCP transport, MCP server library, embeddings/vector store).

## Quickstart

```bash
cp .env.example .env   # fill in ANTHROPIC_API_KEY (or OPENAI_API_KEY)
docker compose up --build
curl -X POST localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What MCP transport does ragmesh use, and why?"}'
```

That's the only secret required — retrieval (embeddings + FAISS) needs no
API key at all (see `project-docs/adr/0003`).

Also published on [PyPI](https://pypi.org/project/ragmesh/) (`pip install ragmesh`)
— note that installing the package alone only gives you the `ragmesh` CLI and
library code; it still needs a running MCP retrieval server (`RAGMESH_MCP_SERVER_URL`)
to talk to, since retrieval is a real network service, not a bundled dependency.
`docker compose up` above is the fastest way to get both pieces running together.

## Extensions in this fork

Added on top of upstream ragmesh (original work by Sahil Bali, Apache-2.0):

1. **Hybrid retrieval inside the MCP server.** `retrieval.py` now supports `vector`, `bm25`
   and `hybrid` modes. Hybrid fuses the FAISS ranking and a BM25 ranking with Reciprocal
   Rank Fusion (`score = sum of 1 / (60 + rank)`). The agent still sees one
   `search_documents_tool`; the mode is server-side config (`RAGMESH_RETRIEVAL_MODE`,
   default `hybrid`). BM25 is built from the chunks already stored in the FAISS docstore,
   so there is no extra index file.
2. **Langfuse tracing.** One trace per `POST /chat`, with the MCP retrieval call visible as
   its own span (query, retrieved chunks, latency). Off by default; set `LANGFUSE_PUBLIC_KEY`
   and `LANGFUSE_SECRET_KEY` to enable. See `src/ragmesh/tracing.py`.
3. **Groq support** via `RAGMESH_LLM_PROVIDER=groq` (optional `groq` extra), so the whole
   stack runs on a free LLM key.
4. **Retrieval eval.** `eval/run_eval.py` compares the three modes on 19 labelled questions
   (hit rate @k and MRR): `uv run python eval/run_eval.py --k 4`.

### Results

| Mode | Hit@4 | MRR |
|---|---|---|
| vector | TODO | TODO |
| bm25 | TODO | TODO |
| hybrid | TODO | TODO |

### Trace screenshot

TODO: add a Langfuse trace screenshot showing the agent steps and the MCP call span.

## Local development

```bash
uv sync --all-extras
uv run pytest tests/unit -v      # hermetic: no network, no model downloads
uv run ruff check .
uv run mypy src
```

Building the FAISS index locally (outside Docker):

```bash
uv run python -m ragmesh.ingest
uv run ragmesh "What transport does ragmesh's MCP server use?"
```

## Project layout

```
src/ragmesh/
  config.py, llm.py       # env-driven settings, provider-agnostic chat model
  ingest.py, retrieval.py # build + query the FAISS index
  mcp_server/server.py    # FastMCP retrieval server (streamable-http)
  agent.py                # MCP client + LangGraph agent, build-once/cache
  api.py, cli.py          # FastAPI POST /chat, thin CLI
project-docs/
  adr/                    # architecture decision records
  architecture-rationale.md, developer-guide.md
tests/unit/                # hermetic, fake models/embeddings
tests/integration/         # opt-in: real docker compose + live LLM key
```
