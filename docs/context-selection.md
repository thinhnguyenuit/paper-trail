# Token-Aware Context Selection

Paper Trail bounds every model request to a configurable token window so system instructions, future retrieved passages, model output, and recent conversation history fit predictably without silently overflowing the upstream model's context limit.

## Configuration

Token budgets are configured via environment variables in [`Settings`](../src/paper_trail/config.py) and exposed to `POST /v1/chat` through [`ContextBudgetDep`](../src/paper_trail/dependencies.py):

| Environment Variable | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `CONTEXT_WINDOW_TOKENS` | `int` | `8192` | `> 0` | Total token window allocated to a single model request (input + output). |
| `SYSTEM_INSTRUCTIONS_TOKEN_BUDGET` | `int` | `512` | `>= 0` | Minimum tokens reserved for system instructions. |
| `RETRIEVED_PASSAGES_TOKEN_BUDGET` | `int` | `1024` | `>= 0` | Minimum tokens reserved for retrieved document passages (reserved slot for future RAG integration). |
| `MODEL_OUTPUT_TOKEN_BUDGET` | `int` | `1024` | `> 0` | Tokens reserved for the assistant's generated reply. |

Startup validation enforces:

```text
SYSTEM_INSTRUCTIONS_TOKEN_BUDGET
  + RETRIEVED_PASSAGES_TOKEN_BUDGET
  + MODEL_OUTPUT_TOKEN_BUDGET
  < CONTEXT_WINDOW_TOKENS
```

This guarantees a strictly positive remaining budget (`ContextBudget.available_conversation_tokens > 0`) for conversation history and the current user message.

## Token Estimation and Complete-Turn Truncation

[`select_conversation_context`](../src/paper_trail/conversations/context.py) selects which persisted turns are sent to the model:

1. **Conservative token estimation**: [`ApproxTokenCounter`](../src/paper_trail/conversations/context.py) is a deterministic, zero-dependency UTF-8 estimator (`0` for `""`, otherwise `max(1, (len(text.encode("utf-8")) + 3) // 4)`) plus `MESSAGE_OVERHEAD_TOKENS = 4` per message for role/framing overhead. Callers can inject any custom [`TokenCounter`](../src/paper_trail/conversations/context.py) implementation (for example, a model-specific tokenizer).
2. **Budget reservation**:
   - System instructions reserve `max(budget.system_instructions_tokens, actual_system_tokens)`.
   - Retrieved passages reserve `max(budget.retrieved_passages_tokens, actual_passages_tokens)`.
   - Model output reserves `budget.model_output_tokens`.
   - The remaining budget for conversation turns and the current user message is `context_window_tokens - reserved_system - reserved_passages - model_output_tokens`.
3. **Complete-turn contiguous suffix**:
   - The current user message must fit in the remaining conversation budget; otherwise [`PromptTooLargeError`](../src/paper_trail/conversations/exceptions.py) is raised.
   - Persisted turns are scanned from newest to oldest (`reversed(turns)`). Each turn is accounted for as an atomic pair (`user_message` + `assistant_reply`); Paper Trail never splits a turn into a dangling user message or assistant reply.
   - Scanning stops immediately on the first turn that does not fit so the selected history is always a contiguous recent suffix in chronological order (an oversized recent turn is never skipped to pull in a smaller older turn).
   - If zero prior turns fit, only the current user message (and optional system message) is sent.

## Monotonic Turn Numbering After Truncation

In [`prepare_turn`](../src/paper_trail/conversations/service.py), the candidate `PendingTurn.number` is always computed from the persisted turns loaded from the repository (`turns[-1].number + 1 if turns else 0`), never from the number of turns retained after token-budget truncation.

Even when older turns—or all prior turns—are dropped from the model prompt:

- `PendingTurn.number` remains strictly monotonic relative to persisted database state.
- Concurrent follow-up requests after truncation compute the same next turn number and race on the primary key `(conversation_id, turn_number)`, ensuring exactly one request persists and the concurrent loser fails cleanly with `ConversationConflict` (`HTTP 409`).

## Oversized Prompt Error Contract (`422`)

When the current user message (or oversized system instructions / retrieved passages) exceeds the remaining token budget, [`select_conversation_context`](../src/paper_trail/conversations/context.py) raises `PromptTooLargeError`, which `POST /v1/chat` maps to `HTTP 422`:

```http
HTTP/1.1 422 Unprocessable Entity
Content-Type: application/json

{"detail": "Message exceeds available context token budget"}
```

When `422` is returned:

- The upstream LLM client is **not** called.
- **No** failed or partial turn is persisted.
- Any acquired inference concurrency slot is released immediately.

## Future RAG Integration Hook

Paper Trail intentionally reserves `RETRIEVED_PASSAGES_TOKEN_BUDGET` without coupling context selection to any specific retrieval pipeline:

- [`ContextBudget.retrieved_passages_tokens`](../src/paper_trail/conversations/context.py) reserves space for retrieved context out of the box.
- [`select_conversation_context`](../src/paper_trail/conversations/context.py) accepts an optional `retrieved_passages: Sequence[str] = ()` argument. When a future retrieval step passes retrieved chunks, their estimated tokens are accounted for via `max(budget.retrieved_passages_tokens, actual_passages_tokens)` so conversation history automatically shrinks (or rejects with `PromptTooLargeError`) before calling the model.
