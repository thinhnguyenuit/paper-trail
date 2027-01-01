# Resource Controls

Paper Trail enforces per-user request quotas, global concurrent inference limits, and bounded queue wait times on `POST /v1/chat` so bursts of traffic or slow upstream model calls cannot exhaust compute or Neon Postgres connection capacity.

## Configuration

All resource controls are configured via environment variables in [`Settings`](../src/paper_trail/config.py):

| Environment Variable | Type | Default | Constraints | Description |
| --- | --- | --- | --- | --- |
| `USER_QUOTA_REQUESTS` | `int` | `60` | `> 0` | Maximum chat requests allowed per authenticated user (`sub`) within each quota window. |
| `USER_QUOTA_WINDOW_SECONDS` | `int` | `60` | `> 0` | Fixed quota window duration in seconds (aligned to Unix epoch buckets). |
| `MAX_CONCURRENT_INFERENCES` | `int` | `8` | `> 0` | Maximum number of simultaneous in-flight chat inferences permitted across all workers. |
| `INFERENCE_QUEUE_TIMEOUT_SECONDS` | `float` | `5.0` | `>= 0` (finite) | Maximum seconds a request waits for a free inference slot before failing fast. Set to `0` to disable queueing. |
| `RETRY_AFTER_SECONDS` | `int` | `5` | `> 0` | Value returned in the `Retry-After` response header when concurrent inference capacity is saturated (`503`). |
| `INFERENCE_LEASE_TTL_SECONDS` | `int` | `120` | `> 0` | Expiration TTL in seconds for Postgres inference leases so slots held by a crashed worker are automatically reclaimed. |

## Enforcement Order

When an authenticated request reaches `POST /v1/chat`, [`ResourceLimiter.acquire`](../src/paper_trail/limits/controller.py) runs before [`handle_conversation`](../src/paper_trail/conversations/service.py):

1. **Per-user quota check first**: The caller's `sub` claim is checked and incremented atomically for the current fixed window (`floor(now) // window_seconds * window_seconds`). Enforcing quotas before waiting in the inference queue guarantees that quota-exhausted users fail fast with `429` without occupying queue spots for other users.
2. **Bounded concurrent inference slot**: The request acquires an inference slot (an `asyncio.Semaphore` slot in `InMemoryResourceLimiter`, or a leased row in `inference_leases` in `PostgresResourceLimiter`), waiting up to `INFERENCE_QUEUE_TIMEOUT_SECONDS` if all slots are currently busy.
3. **Guaranteed slot release**: The inference slot or lease is always released in `finally:` when the request completes—including when `ConversationNotFound`, `ConversationConflict`, `LLMUnavailable`, `LLMTimeout`, or `LLMInvalidResponse` is raised.

## HTTP Retry Contract

Both `429` and `503` responses return a JSON [`ErrorResponse`](../src/paper_trail/conversations/schema.py) body (`{"detail": "..."}`) and document the `Retry-After` header in the OpenAPI schema for `POST /v1/chat`:

### Per-User Quota Exceeded (`429 Too Many Requests`)

```http
HTTP/1.1 429 Too Many Requests
Content-Type: application/json
Retry-After: 20

{"detail": "User request quota exceeded; retry later"}
```

- `Retry-After` is a positive integer (`>= 1`) equal to the remaining seconds until the current user quota window resets (`ceil(window_end - now)`, clamped to `>= 1`).
- Quotas are isolated per authenticated user (`sub`); one user reaching `429` does not block other users.

### Inference Capacity Saturated (`503 Service Unavailable`)

```http
HTTP/1.1 503 Service Unavailable
Content-Type: application/json
Retry-After: 5

{"detail": "Inference capacity saturated; retry later"}
```

- Returned when all `MAX_CONCURRENT_INFERENCES` slots remain occupied past `INFERENCE_QUEUE_TIMEOUT_SECONDS`.
- `Retry-After` is set to `RETRY_AFTER_SECONDS` (an integer `>= 1`).
- Note that `503` with `{"detail": "Model unavailable"}` (without `Retry-After`) indicates an upstream model provider outage (`LLMUnavailable`) rather than local concurrency saturation.

### Client Guidance

- Honor the integer `Retry-After` header before retrying and add a small random jitter (for example, `+0–500ms`) to prevent synchronized retry storms at window boundaries.
- Do not retry `401`, `404`, `413`, or `422` errors.

## Multi-Worker Coordination and Neon PgBouncer Compatibility

Alembic revision `004` ([`migrations/versions/004_resource_limits.py`](../migrations/versions/004_resource_limits.py)) creates two coordination tables used by [`PostgresResourceLimiter`](../src/paper_trail/limits/controller.py):

- `user_quota_windows (owner_id TEXT, window_start BIGINT, request_count INTEGER CHECK (request_count >= 0), PRIMARY KEY (owner_id, window_start))`
- `inference_leases (lease_id UUID PRIMARY KEY, owner_id TEXT, expires_at TIMESTAMPTZ)` with index `ix_inference_leases_expires_at (expires_at)`

`PostgresResourceLimiter` is designed specifically for Neon Postgres pooled `DATABASE_URL` endpoints running PgBouncer in **transaction pooling** mode:

- **No session-level locks**: Lease acquisition uses `SELECT pg_advisory_xact_lock(hashtext(current_schema()), <lock_id>)`, which is strictly transaction-scoped and automatically released on `COMMIT` or `ROLLBACK`. Session-scoped `pg_advisory_lock` is never used.
- **Atomic quota increments**: Per-user quotas execute a single-statement `INSERT ... ON CONFLICT (owner_id, window_start) DO UPDATE ... WHERE request_count < max RETURNING request_count`, requiring no multi-statement transaction.
- **Short transactions only**: Database connections are never held open while sleeping between queue polls or while an upstream LLM inference is in flight. Each acquire/release step opens a short connection, commits, and closes immediately.
- **Crash recovery via lease TTL**: Every lease acquisition first deletes expired rows (`DELETE FROM inference_leases WHERE expires_at <= now`). If a worker crashes mid-request before running its `finally:` cleanup, its lease is automatically reclaimed once `INFERENCE_LEASE_TTL_SECONDS` elapses. Set `INFERENCE_LEASE_TTL_SECONDS` safely above `LLM_TIMEOUT_SECONDS` (default `120s` vs `60s`) so healthy slow inferences are never reclaimed early.

## Sizing Concurrency Against Neon Postgres Connection Limits

Both `PostgresConversationRepository` and `PostgresResourceLimiter` use async SQLAlchemy Core with the psycopg driver and `NullPool`. Each database operation closes its connection before the next LLM call. Even so, concurrent workers share Neon's pooled `DATABASE_URL` connection capacity during bursts:

- **During active inference**: Each completed chat turn performs up to 5 brief database operations (quota increment, lease acquire, `get_turns`, `append_turn`, lease release), none of which overlap with the upstream LLM wait.
- **During queue contention**: Queued requests poll `inference_leases` every `25ms` until `INFERENCE_QUEUE_TIMEOUT_SECONDS` expires. A large backlog of simultaneously queued requests across many workers increases connection turnover on PgBouncer.
- **Sizing rules of thumb**:
  - Keep `MAX_CONCURRENT_INFERENCES` aligned with both your upstream LLM rate limits and the number of simultaneous turn reads/writes your Neon compute size supports.
  - Bound total ingress concurrency per worker (for example, via Uvicorn `--limit-concurrency` or reverse-proxy connection limits) so `workers * peak_concurrent_requests` stays comfortably below your Neon pooled connection limit (typically up to 10,000 client connections on Neon PgBouncer, backed by a much smaller Postgres `max_connections` pool determined by compute CU size).
  - Keep `INFERENCE_QUEUE_TIMEOUT_SECONDS` modest (default `5.0s`) so clients fail fast with `503` + `Retry-After` rather than piling up polling connections during sustained saturation.
  - Set `INFERENCE_LEASE_TTL_SECONDS` greater than `LLM_TIMEOUT_SECONDS * (LLM_MAX_RETRIES + 1)` so active leases outlive worst-case upstream model calls.
