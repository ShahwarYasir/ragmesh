# ragmesh

![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-informational)

Retrieval as a mesh of MCP services: an agentic RAG platform built on
LangGraph. A single ReAct-style agent talks to a real MCP retrieval server
over the network (not an in-process function call), backed by a local FAISS
vector store. Provider-agnostic (Anthropic / OpenAI / Bedrock / Groq).

The sample corpus is this repo's own documentation (`README.md` + `project-docs/adr/`).
Ask it how its own retrieval pipeline works.

**Credits.** This is an extended fork of
[BaliDataMan/ragmesh](https://github.com/BaliDataMan/ragmesh) by Sahil Bali
(Apache-2.0). The architecture, the MCP server and the agent are his. The additions
are listed under [Extensions in this fork](#extensions-in-this-fork).

## Architecture

```mermaid
flowchart LR
    User -->|POST /chat| API[FastAPI agent-api]
    API --> Agent[LangGraph agent using create_agent]
    Agent -->|MCP over streamable-http| MCP[FastMCP retrieval server]
    MCP --> Search[Hybrid search: FAISS vectors + BM25, fused with RRF]
    Docs[README and ADR docs] -->|embedded at image build time| Search
    API -.->|one trace per request| LF[Langfuse]
```

`agent-api` and `mcp-server` are separate containers on a Docker network. The
retrieval tool is a real network service, not a decorated Python function.
See `project-docs/architecture-rationale.md` for the full reasoning behind every
structural choice, and `project-docs/adr/` for the three closest judgment calls
(MCP transport, MCP server library, embeddings/vector store).

## Quickstart

```bash
cp .env.example .env   # fill in ANTHROPIC_API_KEY (or OPENAI_API_KEY, or GROQ_API_KEY)
docker compose up --build
curl -X POST localhost:8080/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What MCP transport does ragmesh use, and why?"}'
```

That's the only secret required. Retrieval (embeddings + FAISS + BM25) needs no
API key at all (see `project-docs/adr/0003`).

### Using a free LLM key (Groq)

In `.env`:

```
RAGMESH_LLM_PROVIDER=groq
RAGMESH_LLM_MODEL=openai/gpt-oss-120b
GROQ_API_KEY=your_key_here
```

The free tier allows 8,000 tokens per minute for this model, so one request that
carries more than that is rejected with a 413 error. The extensions below keep
requests small for this reason.

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `RAGMESH_LLM_PROVIDER` | `anthropic` | `anthropic`, `openai`, `bedrock` or `groq` |
| `RAGMESH_LLM_MODEL` | `claude-sonnet-4-5-20250929` | Chat model name |
| `RAGMESH_RETRIEVAL_MODE` | `hybrid` | `vector`, `bm25` or `hybrid` (read by the MCP server) |
| `RAGMESH_MCP_SERVER_URL` | `http://localhost:8000/mcp` | Where the agent finds the retrieval server |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | empty | Set both keys to turn tracing on |

### Running without Docker (for example on Windows)

Use three terminals in the project folder:

```bash
uv sync --all-extras
uv run python -m ragmesh.ingest                    # build the index once
uv run python -m ragmesh.mcp_server.server         # terminal 1: retrieval server
uv run uvicorn ragmesh.api:app --port 8080         # terminal 2: agent API
```

Then send a question to `http://localhost:8080/chat` as in the Quickstart.

## Extensions in this fork

1. **Hybrid retrieval inside the MCP server.** `retrieval.py` supports `vector`,
   `bm25` and `hybrid` modes. Hybrid fuses the FAISS ranking and a BM25 ranking with
   Reciprocal Rank Fusion (score = sum of 1 / (60 + rank)). The agent still sees one
   `search_documents_tool`. The mode is server-side config. BM25 is built from the
   chunks already stored in the FAISS docstore, so there is no extra index file.
2. **Langfuse tracing.** One trace per `POST /chat`, with each MCP retrieval call
   visible as its own span (query, retrieved chunks, latency). Off unless both
   Langfuse keys are set. See `src/ragmesh/tracing.py`.
3. **Groq support** through `RAGMESH_LLM_PROVIDER=groq` (optional `groq` extra), so the
   whole stack runs on a free LLM key.
4. **Guardrails against runaway context.** The model chooses the `k` argument of the
   search tool itself, and in testing it asked for `k=10` and `k=200`. The MCP server
   now caps `k` at 4. The system prompt also asks the agent to search at most twice
   and to say so when the docs do not contain the answer, instead of answering from
   general knowledge. The two-search limit is a prompt instruction, not a hard limit.
5. **Retrieval evaluation.** `eval/run_eval.py` compares the three modes on two small
   labelled sets and reports hit rate @k and MRR.
6. **Portable source paths.** Chunk sources are stored with forward slashes, so
   citations and the eval behave the same on Windows and Linux.

## Evaluation

`eval/run_eval.py` compares the three retrieval modes on two small labelled sets over
this repo's own docs and reports hit rate @k and MRR. A query counts as a hit if one of
the top-k chunks comes from the expected source file and contains the expected phrase.

```bash
uv run python -m ragmesh.ingest
uv run python eval/run_eval.py --k 4
uv run python eval/run_eval.py --k 4 --questions eval/questions_keyword.json
```

Results and caveats are in [docs/EVALUATION.md](project-docs/EVALUATION.md). They are kept
outside this file on purpose: the README is part of the indexed corpus, so editing it
changes the chunks and can shift the numbers.

## Tracing

![Langfuse trace](project-docs/langfuse-trace.png)

A trace for the question "Compare the three ADRs". The model asked for `k=200` and the
MCP server returned 4 chunks. Each search call took about 0.3 s, and most of the total
time was spent in the model calls.

## Tested

- Hermetic unit tests (`uv run pytest tests/unit -v`): hybrid retrieval, RRF maths,
  mode switching, the `k` cap, the MCP tool contract and the API.
- The eval (see [docs/EVALUATION.md](project-docs/EVALUATION.md)), run on Windows with local embeddings.
- The full stack with `docker compose up --build` and Groq as the LLM, using ten
  questions about the docs, with traces visible in Langfuse.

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

The upstream package is also on [PyPI](https://pypi.org/project/ragmesh/)
(`pip install ragmesh`), but that release does not include the extensions in this fork.
Either way it needs a running MCP retrieval server (`RAGMESH_MCP_SERVER_URL`), since
retrieval is a real network service.

## Project layout

```
src/ragmesh/
  config.py, llm.py       # env-driven settings, provider-agnostic chat model
  ingest.py, retrieval.py # build the index; vector / BM25 / hybrid search
  mcp_server/server.py    # FastMCP retrieval server (streamable-http), k capped at 4
  agent.py                # MCP client + LangGraph agent, build-once/cache
  api.py, cli.py          # FastAPI POST /chat, thin CLI
  tracing.py              # optional Langfuse tracing
eval/
  run_eval.py             # compares vector / bm25 / hybrid
  questions.json          # 20 paraphrased questions
  questions_keyword.json  # 14 keyword-style queries
docs/
  langfuse-trace.png, EVALUATION.md
project-docs/
  adr/                    # architecture decision records
  architecture-rationale.md, developer-guide.md
tests/unit/               # hermetic, fake models/embeddings
tests/integration/        # opt-in: real docker compose + live LLM key
```
