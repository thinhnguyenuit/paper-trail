# Feature backlog

## Before handling real financial data or sharing the service

- [ ] **Authentication and conversation ownership.** Choose an identity provider,
  authenticate chat requests, associate every conversation with an owner and scope
  both reads and writes to that owner. Decide how to isolate existing unowned data.
  Test that a second user with a valid conversation UUID cannot read or append turns.
- [ ] **Data protection and retention.** Define storage and backup encryption,
  approved model destinations, deletion deadlines and user-initiated deletion.
  Verify deletion covers stored messages and any future document indexes.
- [ ] **Resource controls.** Set per-user quotas and concurrent inference limits,
  bound queue time and return a documented retry response under load.
  Test concurrent requests across workers.
- [ ] **Database migrations.** Introduce versioned upgrades before changing the
  schema. Test upgrades on a copy of an existing SQLite database, including
  backup and restore. Preserve turn numbers and conversation IDs.

## Model quality and retrieval

- [ ] **Token-aware context selection.** Budget for system instructions, retrieved
  passages and model output. Include recent complete turns within the remaining
  budget. Test oversized prompts and concurrent appends after truncation.
- [ ] **Document ingestion and retrieval.** Validate supported financial document
  formats, retain source references and enforce access controls during retrieval.
  Evaluate citations and behavior when evidence is missing.
- [ ] **Provider compatibility tests.** Run an opt-in smoke test against a pinned
  Ollama version and model. Verify completed, truncated and timeout behavior.

## Operations

- [ ] **Privacy-safe observability.** Add request IDs, structured error logs,
  latency and failure metrics. Test that messages, replies, keys and raw provider
  error bodies never appear in logs or traces.
- [ ] **Readiness and deployment.** Keep `/health` as a liveness check. Add a
  bounded readiness check for storage and model availability, and document TLS,
  persistent volumes, worker limits and recovery procedures.
- [ ] **SQLite contention.** Load-test simultaneous writes, distinguish temporary
  lock timeouts from stale turns and document safe retries. Use measured load
  to decide when to move to a server database.
