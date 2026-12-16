# ClimateClaw

ClimateClaw is a Python service for building AI-assisted climate-data workflows. It provides the API, conversation handling, model prompting, persistent thread storage, and tool orchestration needed to support interactive work with climate data.

The project integrates LiteLLM-native prompting, MongoDB-backed conversation states, and MCP-based tool execution for code execution, web/documentation search, code retrieval, and domain-specific automation.

## Highlights
- FastAPI app with strict auth parity to the production Rust service (`/api/chatbot/*`)
- Streaming responses via LiteLLM/OpenAI-compatible SSE (`application/x-ndjson`) with code + image variants
- Persistent conversation threads in MongoDB and JSONL files (`threads/`), plus per-user scratch space (`cache/`)
- MCP manager that wires the backend to dedicated tool servers
- Docker compose stack with the backend and MCP servers; connects to an external LiteLLM proxy (the dev stack runs its own)
- Comprehensive pytest suite covering auth, prompting, storage, litellm client helpers, and route matrices
- Web-search MCP server for ICON model + DKRZ/HPC docs with cancellable OpenAI Web Search calls

## Quick Start (deployment)

### Requirements
- `podman` or `docker`
- Credentials & headers for the Freva auth services

### Configure environment
Create `.env` (used by FastAPI, Docker, and MCP servers). See `.env.example` for guidance.

### Full stack via Docker Compose
```bash
./prod.sh up -d --build
```
Services that start:
- `climateclaw`: FastAPI app (debugpy toggle via `DEBUG=true` for remote debugging session)
- `code-server`: MCP server running the sandboxed Jupyter kernel and exposing `code_interpreter`
- `web-search-server`: MCP server doing web search via OpenAI API and exposing `web_search`

LiteLLM is not part of the production stack. The backend connects to an external
LiteLLM proxy set by `CLIMATECLAW_LITE_LLM_ADDRESS`, authenticating with
`CLIMATECLAW_LITE_LLM_API_KEY`; the containers must be able to reach it.
The backend uses the OpenAI async SDK with the proxy's model IDs directly,
since LiteLLM exposes an OpenAI-compatible interface.
The address can be either the proxy root or its `/v1` base URL.

Bind mounts expose `/work`, logs, threads, and shared `cache` to other Freva services.

### vLLM inference with Apptainer

The Docker Compose stack delegates local-model inference to an OpenAI-compatible
vLLM endpoint. To run that endpoint on a GPU host with Apptainer, copy and
configure the example environment file:

```bash
cp apptainer/.env.example apptainer/.env
```

Set `APPTAINER_BASE_DIR`, `VLLM_OCI_IMAGE`, `VLLM_MODEL`, GPU and serving
settings, and `VLLM_API_KEY` in `apptainer/.env`. Then pull the configured
image and start vLLM:

```bash
./apptainer/vllm/run.sh pull
./apptainer/vllm/run.sh up
```

Use `./apptainer/vllm/run.sh status`, `logs`, and `down` to manage the service.
The runner uses `--nv`, persists Apptainer, Hugging Face, and vLLM caches below
`APPTAINER_BASE_DIR`, and supports additional vLLM options through
`EXTRA_VLLM_ARGS`.

For the dev stack, configure the main `.env` so its LiteLLM can reach the service
(in production, the external LiteLLM proxy is configured to reach it instead):

```bash
CLIMATECLAW_VLLM_MODEL_ID="<model-id>"
CLIMATECLAW_VLLM_API_BASE="http://<vllm-host>:8000/v1"
```

`<vllm-host>` must be reachable from the LiteLLM container. This separation
also lets future deployments replace the locally managed Apptainer service with
dedicated LLM-inference infrastructure without changing ClimateClaw's client
interface.

## Quick Start (local dev)

### Requirements
- `podman` or `docker`

### Configure environment
Create `.env` (used by FastAPI, Docker, and MCP servers). See `.env.example` for guidance.

### Start docker containers in DEV mode
```bash
./dev.sh up -d --build
```

## Repository Layout
| Path | Purpose |
| --- | --- |
| `src/climateclaw/app.py` | FastAPI entrypoint, CORS policy, router registration, app lifespan hooks |
| `src/climateclaw/api/chatbot/*` | HTTP handlers for chat operations (`availablechatbots`, `streamresponse`, `getthread`, etc.) |
| `src/climateclaw/services/streaming/` | LiteLLM client, orchestrator, stream variant definitions, heartbeat helpers |
| `src/climateclaw/services/storage/` | MongoDB + disk-backed persistence (`threads/` JSONL, `cache/` scratch space) |
| `src/climateclaw/services/mcp/` | MCP manager and MCP client |
| `src/climateclaw/services/authentication/` | Authentication: DEV mode auth surpassing OIDC requirements |
| `src/climateclaw/core/` | Settings, prompt assembly, logging, startup checks, available-model parsing |
| `src/climateclaw/tools/` | MCP servers, auth helpers, header gate middleware |
| `prompt_library/` | Baseline system prompts, summary prompts, and few-shot examples (JSONL) |
| `resources/` | Documentation corpora used by the RAG tool (`stableclimgen` seed content) |
| `docker/` | Dockerfiles for base, climateclaw and MCP servers |
| `scripts/` | Dev utilities (`dev_chat.py`, `dev_script.py`, `check_kernel_env.py`) |
| `tests/` | Pytest suite covering auth, prompting, streaming, storage, and endpoints |
| `litellm_config.dev.yaml` | Model catalog of the dev LiteLLM proxy; in production the external proxy's `/v1/models` is used (via `available_chatbots()`) |

Generated artifacts that persist across runs:

- `threads/` (JSONL transcript per thread id)
- `cache/{user_id}/{thread_id}` (LLM-created files, plots, etc.)
- `logs/` (when mounted in Docker)

## Architecture at a Glance
1. **FastAPI layer** enforces auth via `AuthRequired` (Bearer tokens validated against `x-freva-rest-url`), derives stable UUIDv5 pseudonymous user IDs from usernames, and validates per-request headers.
2. **LiteLLM proxy** (`CLIMATECLAW_LITE_LLM_ADDRESS`) provides OpenAI-compatible chat + embeddings endpoints; completions stream into `StreamVariant` classes that normalize assistant text, code blocks, tool hints, images, and server hints.
3. **Persistence** uses MongoDB for storing threads and user feedback.
4. **MCP Manager** (`src/climateclaw/services/mcp/mcp_manager.py`) connects to tool servers listed in `CLIMATECLAW_AVAILABLE_MCP_SERVERS`, discovers tools, exposes OpenAI function schemas to LiteLLM, and routes tool invocations with per-thread session ids.
5. **MCP servers** run as separate ASGI apps (dockerized). Requests flow through `header_gate` so required headers (`mongodb-uri`, `working-dir`) become ContextVars before code executes.
6. **Prompting** loads baseline templates + few-shot examples per model and replays thread history (minus prompts, meta) to LiteLLM, matching the Rust semantics.

## API Surface

| Method | Path | Description | Notes |
| --- | --- | --- | --- |
| `GET` | `/api/chatbot/ping` | Static ping stub | Placeholder |
| `GET` | `/api/chatbot/docs` | Docs payload stub | Placeholder |
| `GET` | `/api/chatbot/help` | Help payload stub | Placeholder |
| `GET` | `/api/chatbot/availablechatbots` | Returns the chat models the LiteLLM proxy serves (its `/v1/models`, without embedding models) | Requires auth |
| `GET` | `/api/chatbot/newthread` | Generates a fresh `thread_id` | Requires auth |
| `POST` | `/api/chatbot/getthread` | Fetches thread contents omitting prompts + redundant StreamEnd variants | Requires auth |
| `POST` | `/api/chatbot/getuserthreads` | Returns recent threads for authenticated user | JSON body: `num_threads`, `page` |
| `POST` | `/api/chatbot/streamresponse` | Starts an SSE stream of `StreamVariant` JSON payloads | Query params: `thread_id`, `input` (required), `chatbot` |
| `POST` | `/api/chatbot/stop` | Initiates stopping of an active conversation | JSON body: `thread_id`; requires auth |

### Streaming contract
- Response type: `application/x-ndjson`
- Each `data:` line is a JSON object with `variant` discriminators (`Assistant`, `Code`, `CodeOutput`, `CodeError`, `Image`, `ServerHint`, `StreamEnd`, etc.).
- Assistant text starts streaming once the model emits non-whitespace text. Leading whitespace is then included with the first text chunk; a tool-only round does not emit an `Assistant` event.
- Code tool calls stream incremental chunks while LiteLLM emits `tool_calls`. When the MCP tool resolves, results are converted back into JSON events and appended to Mongo/disk storage.
- The first chunk is a `ServerHint` carrying the `thread_id`; conversation variants are stored in-memory during streaming and flushed to MongoDB at the end, ensuring replay safety.
- Clients can call `/api/chatbot/stop?thread_id=...` to move a conversation into `STOPPING`; the streaming loop exits and cancels in-flight MCP requests (code, rag, web-search) via the shared `ActiveRequest` registry.

## Persistence, Prompts, and Assets
- **MongoDB (`mongodb_storage.py`)**: canonical record for threads. Each document stores a UUIDv5 pseudonymous `user_id`, `thread_id`, ISO timestamp, topic (summarized via LiteLLM), and serialized `StreamVariant` list.
- **`cache/` scratch**: `create_dir_at_cache()` ensures each user/thread has a writable directory for generated files (plots, CSVs). Entries are sanitized if user IDs contain unsupported characters.
- **Prompt library**: `prompt_library/baseline` contains `starting_prompt.txt`, `summary_prompt.txt`, and `examples.jsonl`. GPT-5 models currently fall back to baseline prompts (warning logged). Customize by adding new prompt sets and updating `_resolve_baseline_dir()` / `_resolve_gpt5_dir_or_placeholder()`.
- **Resources**: `resources/stableclimgen` seeds the RAG MCP server. Drop additional corpora per library folder and list them in `CLIMATECLAW_AVAILABLE_LIBRARIES` inside `src/climateclaw/tools/rag/server.py`.

## MCP Tooling
- **Code interpreter** (`src/climateclaw/tools/code/server.py`): spins up per-session Jupyter kernels, sanitizes input, enforces configurable timeouts, and injects Freva config via environment variables. Outputs include stdout/stderr, display data, and structured errors.
- **Web search server** (`src/climateclaw/tools/web_search/server.py`): calls OpenAI Web Search (`gpt-4.1`) constrained to ICON model + DKRZ/HPC docs. Honors request cancellation.
- **RAG server** (`src/climateclaw/tools/rag/server.py`): indexes documentation with custom loaders + splitters, stores embeddings in MongoDB (`embeddings`), and surfaces a single tool `get_context_from_resources`. LiteLLM requests embed queries through the same proxy (`CLIMATECLAW_LITE_LLM_ADDRESS`).
- **Plugin code search server** (`src/climateclaw/tools/plugin_code_search/server.py`): retrieves code from GitLab repositories used as Freva plugins for climate data analysis (included projects: *Coming Decade*, *ClimXtreme*, *RegiKlim*). Returns scraped code, doc and/or config files as query-relevant context.
- **Header gate** (`src/climateclaw/tools/header_gate.py`): wraps each MCP ASGI app so critical headers become ContextVars and requests fail fast when missing/invalid (e.g., missing Mongo URI yields SSE-friendly JSON-RPC errors).
- **Manager** (`src/climateclaw/services/mcp/mcp_manager.py`): caches clients, discovers tool schemas, exports OpenAI function definitions, and pins MCP session ids to thread ids for deterministic tool contexts.

## Development Workflow
- **Spin up dev stack**: `./dev.sh up -d --build` (FastAPI, rag, code, web-search, LiteLLM). Use `./dev.sh up --build` to tail the app. Local Ollama models require an Ollama server running on the host at port `11434` (for example, `ollama serve`).
- **Unit/functional tests**: `uv run pytest` or focus, e.g. `uv run pytest tests/test_auth.py -k bearer`.
- **Integration: code interpreter**: `CLIMATECLAW_CODE_SERVER_URL=http://localhost:8051 uv run pytest tests/full_integration_tests/test_code_interpreter.py -m integration`.
- **Integration: web-search**: `CLIMATECLAW_WEB_SEARCH_SERVER_URL=http://localhost:8052 uv run pytest tests/full_integration_tests/test_web_search.py -m integration`.
- **Interactive chat**: `uv run python scripts/dev_chat.py` starts a REPL that exercises the same orchestrator logic, persisting outputs to disk and optionally pointing at local MCP servers.

## Scaling & HAProxy
- **Prod scaling**: `./prod.sh up -d --build` generates `docker-compose.scaled.yml` + `haproxy.cfg` via `gen_compose.py`, then launches HAProxy in front of replicas.
- **Dev scaling**: `./dev.sh --scale up -d` produces `docker-compose.dev.scaled.yml` and matching HAProxy config.
- **Replica knobs**: set `CLIMATECLAW_BACKEND_REPLICAS` and `CLIMATECLAW_{RAG|CODE|WEB_SEARCH}_REPLICAS` (default 1). Only MCP servers listed in `CLIMATECLAW_AVAILABLE_MCP_SERVERS` are scaled. `CLIMATECLAW_LITELLM_REPLICAS` only applies when the compose file defines a `litellm` service (dev).
- **Sticky routing**: HAProxy pins backend and MCP tool traffic by `hdr(X-Freva-Thread-Id)`; LiteLLM (dev) stays round-robin.
- **Ports**: HAProxy binds `CLIMATECLAW_TARGET_PORT` for the backend, and `4000` for litellm in dev; MCP frontends bind their configured ports (e.g., 8050/8051/8052) while container instances stay internal.

## Troubleshooting
- **Auth failures**: verify headers include both `Authorization` and `x-freva-rest-url`. Inspect FastAPI logs for the exact HTTP status.
- **Missing models**: check that `CLIMATECLAW_LITE_LLM_ADDRESS` is reachable from the containers and that the proxy lists models for `CLIMATECLAW_LITE_LLM_API_KEY` (its `/v1/models`). Model requests fail with 502 if the proxy can't be reached and 503 if it lists no models.
- **MCP issues**: backend logs warn but continue when tool discovery fails; LiteLLM will simply not emit tool calls. Use `settings.AVAILABLE_MCP_SERVERS` to enable/disable targets explicitly.
- **File access**: Make sure `/work` is mounted read-only where expected.

## License

Copyright (C) 2025, freva-org

This project is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, version 3 of the License.

See the [LICENSE](./LICENSE) file for details.
