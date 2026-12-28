# Database Migrations

Paper Trail manages PostgreSQL schema changes with [Alembic](https://alembic.sqlalchemy.org/).
Configuration lives in `alembic.ini` and revision scripts live under `migrations/versions/`.

## Connection URL (`DATABASE_URL_UNPOOLED`)

Always run DDL migrations against a **direct (unpooled)** Neon connection rather than the `-pooler` endpoint used by the API runtime:

- `migrations/env.py` checks `DATABASE_URL_UNPOOLED` first and falls back to `DATABASE_URL` only if `DATABASE_URL_UNPOOLED` is unset.
- Standard `postgres://` and `postgresql://` URLs are normalized automatically to `postgresql+psycopg://` for SQLAlchemy and `psycopg` 3.
- Never commit connection strings or credentials into `alembic.ini` or source files.

### Applying and inspecting migrations

```bash
export DATABASE_URL_UNPOOLED="postgresql://user:password@ep-example.region.aws.neon.tech/neondb?sslmode=require&channel_binding=require"

# Check the current schema revision
uv run alembic current

# Apply all pending migrations
uv run alembic upgrade head

# Preview SQL without executing it
uv run alembic upgrade head --sql

# Roll back one revision (or `base` to remove all managed tables)
uv run alembic downgrade -1
```

## Stamping an Existing Database

If a database already has `conversation_turns` created by the initial SQL script (`migrations/001_conversation_turns.sql`), you can adopt Alembic in either of two ways:

1. **Stamp the current revision without running DDL** (recommended when the schema already matches revision `001`):

   ```bash
   export DATABASE_URL_UNPOOLED="<direct-neon-url>"
   uv run alembic stamp 001
   uv run alembic current
   ```

2. **Run `uv run alembic upgrade head` directly**: revision `001` uses `CREATE TABLE IF NOT EXISTS`, so upgrading an already-initialized database records revision `001` in `alembic_version` while leaving existing `conversation_turns` rows intact.

## Testing Schema Upgrades on a Temporary Neon Branch

The repository's `neon.ts` branch policy automatically gives every newly created non-default Neon branch a `7d` TTL so migration rehearsals clean themselves up automatically.

1. Create and switch to a temporary Neon branch cloned from your target branch:

   ```bash
   neon checkout mig-test-<short-name>
   ```

2. Obtain the temporary branch's direct (unpooled) connection string and export it as `DATABASE_URL_UNPOOLED` (and `TEST_DATABASE_URL` for integration tests):

   ```bash
   export DATABASE_URL_UNPOOLED="<branch-direct-neon-url>"
   export TEST_DATABASE_URL="$DATABASE_URL_UNPOOLED"
   ```

3. Rehearse the full upgrade, test suite, and rollback cycle against the branch:

   ```bash
   # Author a new revision if adding schema changes
   uv run alembic revision -m "describe change"

   # Upgrade the temporary branch and verify status
   uv run alembic upgrade head
   uv run alembic current

   # Run the full test suite against Postgres
   uv run pytest --cov --cov-fail-under=90

   # Verify downgrade and re-upgrade succeed cleanly
   uv run alembic downgrade -1
   uv run alembic upgrade head
   ```

4. Only after the temporary branch rehearsal passes, run `uv run alembic upgrade head` against the production/default branch's `DATABASE_URL_UNPOOLED`. The temporary Neon branch expires automatically after 7 days per `neon.ts` (or can be deleted immediately once verified).

## Backup and Restore Preserving `conversation_id` and `turn_number`

`conversation_turns` stores turns keyed by `(conversation_id, turn_number)` with UTF-8 payloads stored in `BYTEA` columns (`user_message`, `assistant_reply`) so strings containing NUL bytes round-trip cleanly.

### Logical backup before a migration

Use `pg_dump` in custom format (`-Fc`) against `DATABASE_URL_UNPOOLED` to capture exact `UUID`, `BIGINT`, and `BYTEA` values alongside constraints and `alembic_version`:

```bash
export DATABASE_URL_UNPOOLED="<direct-neon-url>"
pg_dump --format=custom --no-owner --no-privileges \
  --table=conversation_turns --table=alembic_version \
  --file="paper_trail_backup_$(date -u +%Y%m%dT%H%M%SZ).dump" \
  "$DATABASE_URL_UNPOOLED"
```

### Restoring into a target schema or branch

Restore into a clean branch or database (or after recreating the schema at the target Alembic revision):

```bash
pg_restore --no-owner --no-privileges --single-transaction \
  --dbname="$DATABASE_URL_UNPOOLED" \
  paper_trail_backup_<timestamp>.dump
```

When restoring data-only into a freshly migrated database (`uv run alembic upgrade head`), pass `--data-only --table=conversation_turns` so `alembic_version` and schema DDL remain managed by Alembic.

### Verifying `conversation_id` and `turn_number` integrity

After any backup/restore or schema upgrade, verify row counts, primary-key ordering, and exact byte preservation:

1. Quick SQL check:

   ```sql
   SELECT COUNT(*) AS turn_count,
          COUNT(DISTINCT conversation_id) AS conversation_count,
          MIN(turn_number) AS min_turn,
          MAX(turn_number) AS max_turn
   FROM conversation_turns;
   ```

2. Programmatic snapshot verification via `paper_trail.db`:
   - `snapshot_conversation_turns(database_url)` reads all rows ordered by `(conversation_id, turn_number)`.
   - `restore_conversation_turns(database_url, records)` replays a snapshot in a single transaction.
   - `verify_conversation_turns_snapshot(database_url, expected)` asserts exact equality of every `conversation_id`, `turn_number`, `user_message`, and `assistant_reply` byte payload.
