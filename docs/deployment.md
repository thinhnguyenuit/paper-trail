# Deployment Guide

This guide covers production readiness probes, TLS configuration, Neon Postgres connection management, worker sizing, and operational recovery procedures for Paper Trail.

> **Security notice:** Paper Trail does not currently implement authentication or conversation ownership checks. Do not expose the service directly to untrusted networks without placing it behind an authenticated gateway or private ingress.

## 1. Health Checks: Liveness vs Readiness

Paper Trail separates process liveness from dependency readiness:

| Endpoint | Purpose | External I/O | Healthy | Unhealthy |
| --- | --- | --- | --- | --- |
| `GET /health` | Process liveness | None | `200` (`{"200": "Healthy"}`) | Process unresponsive |
| `GET /health/ready` | Traffic readiness | Bounded Neon Postgres `SELECT 1` + bounded `GET <PROVIDER_URL>/models` | `200` (`status: "ready"`) | `503` (`status: "not_ready"`) |

### Readiness Behavior and Configuration

- `GET /health/ready` runs the storage and model provider probes **concurrently**, bounding total wall-clock time to `READINESS_TIMEOUT_SECONDS` (default `2.0`, must be `> 0`).
- **Storage check**: Executes `SELECT 1` through the shared session factory. The readiness timeout covers both connecting and executing the query.
- **Model provider check**: Sends `GET <PROVIDER_URL>/models` with `Authorization: Bearer <PROVIDER_KEY>` via `httpx.AsyncClient`. HTTP `2xx` is treated as `"ok"`; non-`2xx`, network errors, and timeouts return `"unavailable"`.
- **No secret leakage**: Responses contain only `status` and `latency_ms` per dependency (`storage`, `model`). Connection strings, API keys, hostnames, raw DB exceptions, and upstream response bodies are never returned.

Example `200 OK` response:

```json
{
  "status": "ready",
  "checks": {
    "storage": { "status": "ok", "latency_ms": 14.2 },
    "model": { "status": "ok", "latency_ms": 48.7 }
  }
}
```

### Probe Sizing Rules

- Set your orchestrator's readiness probe timeout slightly **above** `READINESS_TIMEOUT_SECONDS` (for example, `READINESS_TIMEOUT_SECONDS=2.0` with `timeoutSeconds: 4`) so the orchestrator observes the structured `503` body rather than aborting the request early.
- Keep `GET /health` as the **liveness** probe only. Never point a liveness probe at `/health/ready`: transient Neon Postgres or model provider outages should stop traffic routing, not trigger restart loops.
- Keep `periodSeconds >= 10` on `/health/ready` so probe traffic does not add unnecessary connection churn across many replicas.

### Kubernetes Example

```yaml
env:
  - name: READINESS_TIMEOUT_SECONDS
    value: "2.0"
livenessProbe:
  httpGet:
    path: /health
    port: 8000
  initialDelaySeconds: 5
  periodSeconds: 15
  timeoutSeconds: 2
  failureThreshold: 3
readinessProbe:
  httpGet:
    path: /health/ready
    port: 8000
  initialDelaySeconds: 5
  periodSeconds: 10
  timeoutSeconds: 4
  failureThreshold: 3
```

### Google Cloud Run Example

Cloud Run supports a startup probe and a liveness probe. Use `/health/ready` for startup gating and `/health` for ongoing liveness (or configure external load balancer health checks against `/health/ready`):

```yaml
startupProbe:
  httpGet:
    path: /health/ready
    port: 8000
  periodSeconds: 10
  timeoutSeconds: 4
  failureThreshold: 6
livenessProbe:
  httpGet:
    path: /health
    port: 8000
  periodSeconds: 30
  timeoutSeconds: 2
  failureThreshold: 3
```

### Reverse Proxy / FastAPI Cloud

Configure upstream active health checks against `GET /health/ready` expecting HTTP `200` with a 4-second timeout and 10–15 second interval, while keeping container process supervision pointed at `GET /health`.

---

## 2. TLS Configuration

### Inbound Traffic (Ingress / Reverse Proxy)

Terminate TLS at your reverse proxy, load balancer, or managed platform ingress rather than inside Uvicorn:

- Enforce **TLS 1.2+** (prefer TLS 1.3) and HSTS on public endpoints.
- Enforce the 256 KiB request body limit at the proxy as well as the application (`max_body_size=256 * 1024` on `POST /v1/chat`).
- When running Uvicorn behind a trusted proxy, enable proxy headers only for the proxy subnet:

```sh
uvicorn paper_trail.app:api \
  --host 0.0.0.0 \
  --port 8000 \
  --proxy-headers \
  --forwarded-allow-ips="10.0.0.0/8"
```

### Neon Postgres TLS (`DATABASE_URL` & `DATABASE_URL_UNPOOLED`)

Neon requires encrypted client connections. Always include TLS parameters in both pooled and direct connection strings:

```text
postgresql://<role>:<password>@<endpoint>-pooler.<region>.aws.neon.tech/<db>?sslmode=require&channel_binding=require
```

- **`sslmode=require`** enforces encrypted transport. Use **`sslmode=verify-full`** when your runtime image includes up-to-date system CA certificates and you want strict hostname verification against Neon's TLS certificate.
- **`channel_binding=require`** (supported by `psycopg` 3 / `libpq` and enabled by default in Neon Connect strings) binds SCRAM-SHA-256 authentication to the TLS session to mitigate MITM downgrade attacks.

### Model Provider TLS (`PROVIDER_URL`)

- Always use **`https://`** for non-local `PROVIDER_URL` endpoints.
- Rely on verified CA roots (`certifi` / system trust store); never disable TLS certificate verification.
- Treat `PROVIDER_URL` as a high-trust configuration value: Paper Trail sends user messages and conversation history to this endpoint.

---

## 3. Connection Limits & Neon Postgres Pooling

### Pooled vs Direct (Unpooled) Connection Strings

| Variable | Neon Endpoint | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | **Pooled** (`-pooler` hostname, PgBouncer transaction mode) | Runtime application queries and `/health/ready` probes |
| `DATABASE_URL_UNPOOLED` | **Direct** (unpooled hostname) | Schema migrations (`psql -f migrations/...`) and integration tests |

Always apply migrations using the direct URL:

```sh
psql "$DATABASE_URL_UNPOOLED" -v ON_ERROR_STOP=1 -f migrations/001_conversation_turns.sql
```

### Current Runtime Connection Behavior

Each worker creates one async SQLAlchemy engine and one session factory at startup. The conversation repository, resource limiter, and readiness probe share them. Each operation opens its own session and closes it when the operation finishes. Writes commit or roll back as a unit. SQLAlchemy uses psycopg with `NullPool` so Neon handles connection pooling. FastAPI disposes the engine at shutdown.

- Chat requests read any existing history before inference and save completed turns afterward. Quota and lease operations use separate transactions.
- Database connections are **not held open** while waiting on the model provider (`LLM_TIMEOUT_SECONDS`), which avoids tying up Postgres slots during slow LLM generations.
- Peak simultaneous DB connections across the fleet are bounded by:

```text
peak_db_connections ≈ concurrent_db_operations + concurrent_readiness_probes
```

### Neon Sizing & Scale-to-Zero Considerations

- **PgBouncer pooled limits**: Neon's PgBouncer pooler supports up to ~10,000 client connections multiplexed onto the compute's underlying Postgres `max_connections` (which scales with compute size, e.g. ~104 at 0.25 CU, ~450 at 1 CU, ~900 at 2 CU).
- **Scale-to-zero cold starts**: If Neon compute auto-suspends during idle periods, waking compute can take ~0.5–2 seconds. Set `READINESS_TIMEOUT_SECONDS` to `2.0`–`3.0`s (with `failureThreshold: 3`) or disable scale-to-zero for latency-sensitive production deployments.
- **Future application pooling** would require budgeting SQLAlchemy’s `pool_size + max_overflow` across all engines per worker.

```text
replicas × workers_per_replica × pool_max_size + migration_headroom <= target_neon_connection_budget
```

When reusing persistent connections through Neon's transaction-mode PgBouncer, disable server-side prepared statements (`prepare_threshold=None`) to avoid prepared-statement name collisions across pooled backends.

---

## 4. Worker Limits & Process Sizing

Paper Trail is I/O-bound (waiting on Neon Postgres and upstream LLM HTTP responses). Each worker handles many concurrent requests asynchronously on a single event loop.

### Worker Count & Concurrency

- **Containerized deployments (Kubernetes / Cloud Run)**: Prefer `1` worker per `1 vCPU` container and scale horizontally with replicas for cleaner isolation and predictable memory/connection limits.
- **VM / multi-core deployments**: Use `workers = min(2 * vCPU + 1, 4)` as a starting point and benchmark before scaling higher.
- **Backpressure (`--limit-concurrency`)**: Cap in-flight requests per worker so overload returns fast `503` responses instead of exhausting memory, file descriptors, or Neon connection budgets.

Example Uvicorn command:

```sh
uvicorn paper_trail.app:api \
  --host 0.0.0.0 \
  --port 8000 \
  --workers 2 \
  --limit-concurrency 100 \
  --timeout-keep-alive 5 \
  --timeout-graceful-shutdown 65
```

### Graceful Shutdown & Timeouts

- Set `--timeout-graceful-shutdown` (and Kubernetes `terminationGracePeriodSeconds`) slightly **above** `LLM_TIMEOUT_SECONDS` (default `60`s, e.g. `65`–`75`s) so in-flight `/v1/chat` requests can finish and persist their completed turn before a worker exits during rolling deploys.
- Keep `LLM_MAX_RETRIES=0` (default) unless your traffic profile can tolerate amplified tail latency and upstream load during provider degradation.

### Memory & File Descriptors

- Each active chat request can hold up to 256 KiB of request payload, `HISTORY_TURN_LIMIT` recent turns, an active HTTPS connection to `PROVIDER_URL`, and short-lived Postgres sockets.
- Verify the container's open file descriptor limit (`ulimit -n`) is at least `2 × limit_concurrency + 256` per worker (minimum `4096` recommended).

---

## 5. Recovery Procedures

### Neon Postgres Recovery (Point-in-Time Restore & Branching)

Neon retains write-ahead history for instant Point-in-Time Restore (PITR) using copy-on-write branches:

1. **Create an isolated recovery branch** at a timestamp or LSN prior to the incident (via the Neon Console or `neonctl branches create --parent main --point-in-time <RFC3339-timestamp> --name recovery-check`).
2. **Verify data integrity** on the recovery branch using `psql` against its direct connection string:
   ```sh
   psql "$RECOVERY_DATABASE_URL_UNPOOLED" -c "SELECT count(*), max(created_at) FROM conversation_turns;"
   ```
3. **Restore production** using one of two paths:
   - **In-place branch restore**: Restore the production branch from the target timestamp/LSN (`neonctl branches restore <branch> <timestamp>`), which automatically preserves a backup branch of the pre-restore state.
   - **Cutover to the verified branch**: Update `DATABASE_URL` in your secret manager to the recovery branch's **pooled** connection string and roll the application deployment.
4. **Confirm recovery**: Verify `GET /health/ready` returns `200` (`checks.storage.status == "ok"`) and run a synthetic `POST /v1/chat` start + follow-up check.

### Model Provider Outages

- During an upstream provider outage, `GET /health` continues returning `200` (avoiding pod restarts) while `GET /health/ready` returns `503` with `checks.model.status == "unavailable"`.
- Failed chat turns return `502`, `503`, or `504` and are **not persisted** to Postgres, so no database rollback or cleanup is required after a provider outage.
- **Failover**: Update `PROVIDER_URL` and `PROVIDER_KEY` to a healthy OpenAI-compatible Responses API endpoint, trigger a rolling restart, and verify `GET /health/ready` returns `200`.

### Secret Rotation (`DATABASE_URL` and `PROVIDER_KEY`)

Because settings are cached per process (`get_settings()`), secret updates require a rolling restart of all workers. Use dual-credential rotation to avoid downtime:

- **Rotating `DATABASE_URL` (Neon Postgres)**:
  1. Provision a new Neon Postgres role with identical privileges on `conversation_turns` (or rotate via a secondary role).
  2. Update `DATABASE_URL` (and `DATABASE_URL_UNPOOLED` for CI/migration runners) in your secret manager with the new role's pooled/direct connection strings.
  3. Trigger a rolling restart so new workers pick up the updated `DATABASE_URL`.
  4. Verify all replicas report `200` on `GET /health/ready`.
  5. Revoke or drop the old database role.
- **Rotating `PROVIDER_KEY`**:
  1. Create a new API key at your model provider while keeping the old key active.
  2. Update `PROVIDER_KEY` in your secret manager and trigger a rolling restart.
  3. Verify all replicas report `200` on `GET /health/ready` (`checks.model.status == "ok"`).
  4. Revoke the previous API key.

### Safe Rollback Checklist

1. **Confirm schema compatibility**: Keep SQL migrations additive/backward-compatible across release `N` and `N-1` so rolling back application code does not require destructive schema downgrades.
2. **Deploy the previous immutable artifact/image**: Roll back to the last known-good container digest or git commit.
3. **Verify environment variables**: Ensure required variables (`DATABASE_URL`, `PROVIDER_URL`, `PROVIDER_KEY`, `READINESS_TIMEOUT_SECONDS`) match the target version's configuration contract.
4. **Check probes**: Confirm `GET /health` returns `200` and `GET /health/ready` returns `200` across all replicas.
5. **Run a synthetic smoke test**: Send a synthetic `POST /v1/chat` request to start a conversation and a second request with the returned `conversation_id` to confirm read/write persistence against Neon Postgres.
6. **Database restore (only if data corruption occurred)**: Follow the Neon PITR branch recovery procedure above before reopening traffic.
