# Data Protection and Retention

Paper Trail handles financial document conversations and enforces controls across storage and backup encryption, approved model destinations, retention deadlines, user-initiated deletion, and coordinated cleanup of future document indexes.

## Storage and Backup Encryption

Conversation turns (`conversation_turns`) are persisted in Neon Postgres with `user_message` and `assistant_reply` stored as UTF-8 `BYTEA` payloads scoped by `owner_id`.

- **Encryption at rest**: Neon Postgres encrypts primary storage volumes, WAL segments, snapshots, and point-in-time restore (PITR) backups at rest using AES-256.
- **Encryption in transit**: All application (`DATABASE_URL`) and migration/maintenance (`DATABASE_URL_UNPOOLED`) connections to Neon must require TLS with channel binding (`?sslmode=require&channel_binding=require`).
- **Secrets handling**: Connection strings, provider keys, and JWT secrets are stored in Pydantic `SecretStr` fields with `hide_input_in_errors=True` so credentials are never echoed in validation errors or `repr(settings)`.
- **Neon PITR history window**: Neon retains branch history for point-in-time restore according to the project's configured history retention window (typically 24 hours on starter plans and configurable up to 30 days on paid plans). Align the Neon project's history retention window with your compliance deletion SLA so hard-deleted rows age out of backups within the permitted window.
- **Non-default Neon branches (`neon.ts`)**: [`neon.ts`](../neon.ts) configures new non-default branches with an automatic `7d` TTL (`return { ttl: "7d" }`). Non-default development, preview, and migration-rehearsal branches must use **synthetic data only** — never clone real customer financial records into ephemeral branches, and delete temporary branches early once rehearsal is complete.

## Approved Model Destinations

Paper Trail restricts outbound model API requests at startup via `Settings` (`src/paper_trail/config.py`) so prompts and financial context cannot be sent to unapproved or unencrypted endpoints.

| Environment Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `APPROVED_PROVIDER_HOSTS` | No | `localhost,127.0.0.1` | Comma-separated list (or JSON array) of approved model provider hostnames. Normalized to lowercase with whitespace stripped; empty entries are rejected. |
| `REQUIRE_HTTPS_FOR_REMOTE_PROVIDERS` | No | `true` | When `true`, any non-loopback `PROVIDER_URL` host must use `https://`. Loopback hosts (`localhost`, `127.0.0.1`, `::1`) may use `http://` for local runtimes such as Ollama. |
| `MESSAGE_RETENTION_DAYS` | No | `30` | Retention deadline in days (`1`–`3650`) applied to newly persisted conversation turns. |

### Startup Enforcement

- `PROVIDER_URL`'s normalized host must appear in `APPROVED_PROVIDER_HOSTS`; otherwise startup fails fast with a `ValidationError` without echoing secrets.
- When `REQUIRE_HTTPS_FOR_REMOTE_PROVIDERS=true` and the host is not loopback (`localhost`, `127.0.0.1`, `::1`), `PROVIDER_URL` must use `https://`.

### Example: Approved Remote Provider

```bash
export APPROVED_PROVIDER_HOSTS="api.openai.com"
export REQUIRE_HTTPS_FOR_REMOTE_PROVIDERS="true"
export PROVIDER_URL="https://api.openai.com/v1"
export MESSAGE_RETENTION_DAYS="30"
```

## Deletion Deadlines and Retention

Alembic revision `003` (`migrations/versions/003_conversation_retention.py`) adds retention metadata to `conversation_turns`:

- `created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP`
- `expires_at TIMESTAMPTZ NULL`
- Index `ix_conversation_turns_expires_at` on `(expires_at)`

### Lifecycle of Stored Turns

1. **Write**: Every turn saved via `append_turn` records UTC `created_at = now` and `expires_at = now + timedelta(days=MESSAGE_RETENTION_DAYS)`.
2. **Immediate expiration cutoff**: `get_turns` and follow-up `append_turn` queries enforce `AND (expires_at IS NULL OR expires_at > now)`. Once a turn's `expires_at` passes, it is immediately unreadable and cannot be continued — even before the scheduled purge job runs.
3. **Scheduled hard purge**: Run `DataRetentionService.purge_expired()` on a recurring schedule (recommended: daily via a scheduled job or worker using `DATABASE_URL_UNPOOLED` or runtime credentials). This executes `DELETE FROM conversation_turns WHERE expires_at IS NOT NULL AND expires_at <= now` and invokes `purge_expired_data(now)` on every registered `DeletionTarget`.
4. **Backup / PITR expiration**: Hard-deleted turns are immediately removed from active Postgres tables and cease to be recoverable from Neon PITR history once Neon's configured history retention window elapses (total deletion deadline = `MESSAGE_RETENTION_DAYS` + scheduled purge interval + Neon PITR history window).
5. **Quarantined legacy rows (`owner_id IS NULL`)**: Pre-auth rows backfilled before migration `002`/`003` have `owner_id IS NULL` and `expires_at IS NULL`. Regular users cannot read, append to, or delete them; operators must review, assign, or hard-delete them out-of-band via `DATABASE_URL_UNPOOLED`.

## User-Initiated Deletion

Authenticated users can permanently delete their stored conversations (and any associated downstream index entries) at any time:

### Delete a Single Conversation

```http
DELETE /v1/conversations/{conversation_id} HTTP/1.1
Authorization: Bearer <jwt>
```

- Deletes all turns for `conversation_id` where `owner_id = current_user.subject` and invokes `delete_conversation_data(conversation_id, current_user.subject)` on every registered `DeletionTarget`.
- Returns `200 OK` with a `DeletionSummary`:

```json
{
  "deleted_turns": 2,
  "deleted_index_entries": 0
}
```

- Returns `401` if unauthenticated, or `404 Conversation not found` if the conversation does not exist, belongs to another user, or is an unowned legacy row (`owner_id IS NULL`).

### Delete All Data for the Authenticated User

```http
DELETE /v1/conversations HTTP/1.1
Authorization: Bearer <jwt>
```

- Idempotently hard-deletes all turns owned by `current_user.subject` and invokes `delete_owner_data(current_user.subject)` on every registered `DeletionTarget`.
- Returns `200 OK` with `DeletionSummary` (zero counts if no data remains) and leaves all other users' data and quarantined legacy rows untouched.

## Integrating Future Document Indexes (`DeletionTarget`)

Document ingestion and retrieval indexes are implemented separately from this module. To guarantee that user-initiated deletions and scheduled retention purges cover both stored conversation turns and any future document/vector indexes without modifying the HTTP routers, implement the [`DeletionTarget`](../src/paper_trail/protection/service.py) protocol:

```python
from datetime import datetime
from uuid import UUID


class DocumentIndexDeletionTarget:
    async def delete_conversation_data(self, conversation_id: UUID, owner_id: str) -> int:
        """Delete indexed document chunks linked to conversation_id and owned by owner_id."""
        ...

    async def delete_owner_data(self, owner_id: str) -> int:
        """Delete all indexed document chunks owned by owner_id."""
        ...

    async def purge_expired_data(self, now: datetime) -> int:
        """Delete all indexed document chunks whose retention deadline <= now."""
        ...
```

Register the target in `get_deletion_targets()` inside `src/paper_trail/dependencies.py`. `DataRetentionService` will automatically coordinate hard deletion across `ConversationRepository` and every registered `DeletionTarget` and report aggregate counts in `DeletionSummary`.
