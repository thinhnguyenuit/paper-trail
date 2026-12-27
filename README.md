# Paper Trail

FastAPI chat service for a financial document assistant. It sends messages to a
configurable OpenAI-compatible endpoint and stores completed conversation turns in
Neon Postgres. Document retrieval is planned.

**Use locally with synthetic data.** The API has no authentication or ownership checks.
Anyone with a conversation ID can continue it. Messages and replies remain in
Postgres until you remove them. Changing `PROVIDER_URL` sends conversation content
to the configured endpoint.

## Run locally

Install [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/), and `psql`.
Use Python 3.15 or newer. From the repository root:

```sh
uv sync --locked
cp -n .env.example .env
```

From the Neon Console's **Connect** dialog, set `DATABASE_URL` in `.env` to the
pooled connection string. Apply the initial schema once per database using the
direct (unpooled) connection string for the same branch and database. With that
URL available as `DATABASE_URL_UNPOOLED` in your shell, run:

```sh
psql "$DATABASE_URL_UNPOOLED" -v ON_ERROR_STOP=1 -f migrations/001_conversation_turns.sql
```

The app starts with empty conversation history on a fresh database. Existing
SQLite files are untouched, and their conversation IDs are not available in Postgres.

Start Ollama (`ollama serve` if it isn't running). Use `ollama list` to choose an
installed chat model or `ollama pull <model>` to download one. Use its exact name
in chat requests. To use another provider, set `PROVIDER_URL` and `PROVIDER_KEY`
in `.env`. The provider must support the OpenAI-compatible Responses API
and return `status: completed` with text.

```sh
uv run fastapi dev
```

Open [API docs](http://127.0.0.1:8000/docs) or check `GET /health`.
The health check reports application liveness only.

## Chat

```sh
curl http://127.0.0.1:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"msg":"What is a balance sheet?","model":"ornith-1.5:9b"}'
```

Example response:

```json
{"reply":"A statement of assets, liabilities and equity.","conversation_id":"23a5fe5d-ce2f-404f-ae5b-9a780bb64ec6"}
```

Every request requires a non-blank `model` name. To continue, include the returned
UUID as `conversation_id` alongside `msg` and `model`. You can select a different
model on a follow-up. Omit the ID to start a new conversation. In Bruno, select
`local`, set `model` to an installed model, then run **Start Conversation**
followed by **Continue Conversation**.

Messages must contain non-whitespace text and fit within 16,000 characters.
Unknown fields fail validation (422); the whole request is limited to 256 KiB (413).
An unknown conversation returns 404. If two messages race, one may return 409;
resend it to use the updated history. Model failures return 502 (invalid or
incomplete reply), 503 (unavailable) or 504 (timeout). Failed turns are discarded.

## Configuration

Environment variables override `.env`. Restart after changing settings.
If upgrading, rename `OLLAMA_URL` and `OLLAMA_KEY` to `PROVIDER_URL` and
`PROVIDER_KEY`, remove `LLM_PROVIDER` and `OLLAMA_MODEL` from `.env`, and send
the model name in each request.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | Required | Pooled Neon Postgres connection string. Keep credentials out of Git. |
| `HISTORY_TURN_LIMIT` | `20` | Most recent completed turns sent as context. Older turns remain in Postgres. |
| `LLM_TIMEOUT_SECONDS` | `60` | SDK network timeout per attempt. |
| `LLM_MAX_RETRIES` | `0` | Additional SDK attempts for transient failures. |
| `PROVIDER_URL` | `http://localhost:11434/v1` | Trusted OpenAI-compatible API base URL. |
| `PROVIDER_KEY` | `provider_key` | API key or placeholder for local Ollama. Keep real credentials out of Git. |

## Development

Unit tests use temporary SQLite files and run without a Postgres or model server.

```sh
uv run ruff check .
uv run ruff format --check .
uv run ty check .
uv run pytest
```

To include the Postgres integration checks used by CI, set `TEST_DATABASE_URL`
to a direct connection string for a development Postgres database. The test role
must be able to create schemas.

```sh
uv run pytest --cov
```

Set `TEST_LLM_MODEL` to an installed Ollama model to also run the live chat
test. For another Responses API provider, set `TEST_PROVIDER_URL` and
`TEST_PROVIDER_KEY`. The live test sends synthetic messages and uses a temporary
SQLite file. See [TASKS.md](TASKS.md) for feature work and deployment prerequisites.
