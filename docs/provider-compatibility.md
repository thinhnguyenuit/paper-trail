# Provider Compatibility Tests

Paper Trail relies on the OpenAI-compatible Responses API (`POST /v1/responses`) and requires completed, non-empty replies while rejecting truncated replies and enforcing request timeouts.

`tests/test_provider_compatibility.py` verifies this contract at two levels:

1. **Deterministic local HTTP contract tests** (always run in `uv run pytest`): exercise `OpenAIClient`, `AsyncOpenAI`, and the FastAPI `/v1/chat` route against an in-process loopback server and `httpx2.MockTransport` without external network access.
2. **Opt-in live Ollama smoke tests** (gated behind `TEST_OLLAMA_COMPAT=1`): exercise the same client and API flows against a pinned Ollama server and model using synthetic prompts and a temporary SQLite repository.

## Pinned Defaults

| Setting | Pinned default | Notes |
| --- | --- | --- |
| Ollama version | `0.40.26` | Must be `>= 0.13.3`, when Ollama added `POST /v1/responses`. |
| Ollama Docker image | `ollama/ollama:0.40.26` | Explicit semver tag (never `:latest`). |
| Ollama chat model | `qwen2.5:0.5b` | Small, fast chat model suitable for CPU CI runners. |
| Provider base URL | `http://localhost:11434/v1` | Standard local Ollama OpenAI-compatible endpoint. |

Constants live at the top of `tests/test_provider_compatibility.py` (`PINNED_OLLAMA_VERSION`, `PINNED_OLLAMA_IMAGE`, `PINNED_OLLAMA_MODEL`).

## Scenarios Verified

| Scenario | How it is triggered | Expected client & API behavior |
| --- | --- | --- |
| **Version check** | `GET /api/version` on the Ollama base URL | Returns HTTP 200 with a non-empty `version`; matches `TEST_OLLAMA_EXPECTED_VERSION` when set. |
| **Completed** | Synthetic single-turn (`OpenAIClient.chat`) and multi-turn (`POST /v1/chat`) prompts | Provider returns `status: "completed"` with non-empty text; `/v1/chat` returns HTTP 200 and persists completed turns. |
| **Truncated** | `max_output_tokens: 1` on a prompt requiring a long response | Provider returns `status: "incomplete"` with `incomplete_details.reason == "max_output_tokens"`; `get_completed_reply` / `OpenAIClient` raises `LLMInvalidResponse`; `/v1/chat` returns HTTP 502 (`{"detail": "Invalid model response"}`) without leaking partial text or persisting a failed turn. |
| **Timeout** | Short request timeout (`LLM_TIMEOUT_SECONDS=0.001` live / `0.05` local stub) with `LLM_MAX_RETRIES=0` | `AsyncOpenAI` raises `APITimeoutError`; `OpenAIClient` raises `LLMTimeout`; `/v1/chat` returns HTTP 504 (`{"detail": "Model request timed out"}`) and does not persist a failed turn. |

## Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `TEST_OLLAMA_COMPAT` | Unset (disabled) | Set to `1` (or `true`/`yes`) to enable the live Ollama smoke tests. |
| `TEST_LLM_MODEL` | `qwen2.5:0.5b` | Model name sent in live compatibility tests. |
| `TEST_PROVIDER_URL` | `http://localhost:11434/v1` | OpenAI-compatible Responses API base URL. |
| `TEST_PROVIDER_KEY` | `ollama` | API key passed to `AsyncOpenAI` (ignored by local Ollama). |
| `TEST_OLLAMA_EXPECTED_VERSION` | Unset | Optional semver version enforced against `GET /api/version`. |

## Running Locally

### With Docker (pinned version)

Start the pinned Ollama container and pull the pinned model:

```sh
docker run -d --name ollama-compat -p 127.0.0.1:11434:11434 ollama/ollama:0.40.26
docker exec ollama-compat ollama pull qwen2.5:0.5b
```

Run the opt-in compatibility suite:

```sh
TEST_OLLAMA_COMPAT=1 \
TEST_OLLAMA_EXPECTED_VERSION=0.40.26 \
TEST_LLM_MODEL=qwen2.5:0.5b \
TEST_PROVIDER_URL=http://127.0.0.1:11434/v1 \
uv run pytest tests/test_provider_compatibility.py -v
```

Remove the temporary container when finished:

```sh
docker rm -f ollama-compat
```

### With a Local Ollama Installation

Ensure Ollama (`>= 0.13.3`) is running (`ollama serve`) and the model is pulled (`ollama pull qwen2.5:0.5b`), then run:

```sh
TEST_OLLAMA_COMPAT=1 uv run pytest tests/test_provider_compatibility.py -v
```

To target a different installed model or verify a specific local Ollama version, set `TEST_LLM_MODEL` and `TEST_OLLAMA_EXPECTED_VERSION`.

## Running in GitHub Actions

The `.github/workflows/provider-compatibility.yml` workflow is opt-in (`workflow_dispatch`) so standard CI stays fast and deterministic.

Trigger it from the GitHub **Actions** tab (**Provider Compatibility** -> **Run workflow**) or via the GitHub CLI:

```sh
gh workflow run provider-compatibility.yml
```

Optional inputs (`ollama_version` and `model`) default to `0.40.26` and `qwen2.5:0.5b`:

```sh
gh workflow run provider-compatibility.yml -f ollama_version=0.40.26 -f model=qwen2.5:0.5b
```
