# Authentication and Conversation Ownership

Paper Trail protects `POST /v1/chat` with standard OIDC/JWT Bearer authentication and scopes every conversation read and write to the authenticated token subject (`sub`). `GET /health` remains unauthenticated for readiness and liveness checks.

## Configuration

Configure **one** verification mode — either an OIDC JWKS endpoint (`AUTH_JWKS_URL`) for asymmetric keys or a shared HMAC secret (`AUTH_JWT_SECRET`) for local development and testing. Configuring both simultaneously is rejected at startup, and configuring neither fails closed (`401 Invalid authentication credentials` on every chat request).

| Environment Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `AUTH_JWKS_URL` | One of JWKS or secret | `None` | OIDC JWKS URI for asymmetric verification (`RS256`, `ES256`, `EdDSA`, etc.). |
| `AUTH_JWT_SECRET` | One of JWKS or secret | `None` | Symmetric HMAC signing secret (`HS256`, `HS384`, `HS512`) for dev/test or HMAC IdPs. Never logged or included in `repr(settings)`. |
| `AUTH_ISSUER` | Optional (recommended) | `None` | Expected JWT `iss` claim. When set, tokens with a missing or mismatched `iss` are rejected. |
| `AUTH_AUDIENCE` | Optional (recommended) | `None` | Expected JWT `aud` claim. When set, tokens with a missing or mismatched `aud` are rejected. |
| `AUTH_ALGORITHMS` | Optional | `["RS256", "ES256"]` for JWKS; `["HS256"]` for secret | JSON array of allowed JWT signing algorithms. |

### Algorithm Safety

To prevent JWT algorithm-confusion attacks:

- `AUTH_JWKS_URL` only allows asymmetric algorithms (`RS256`, `RS384`, `RS512`, `PS256`, `PS384`, `PS512`, `ES256`, `ES384`, `ES512`, `EdDSA`) and rejects `HS*` or `none`.
- `AUTH_JWT_SECRET` only allows symmetric HMAC algorithms (`HS256`, `HS384`, `HS512`) and rejects `RS*`/`ES*`/`PS*`/`EdDSA` or `none`.
- Every token must include valid `exp` and non-blank `sub` claims. The token's `alg` header is checked against the allowlist before JWKS lookup or signature verification.

### Example: OIDC / JWKS (Production)

```bash
export AUTH_JWKS_URL="https://idp.example.com/.well-known/jwks.json"
export AUTH_ISSUER="https://idp.example.com/"
export AUTH_AUDIENCE="paper-trail-api"
# Optional override (must be asymmetric):
export AUTH_ALGORITHMS='["RS256", "ES256"]'
```

### Example: Symmetric HS256 Secret (Local Development)

```bash
export AUTH_JWT_SECRET="replace-with-a-32-plus-byte-random-secret"
export AUTH_ISSUER="paper-trail-local"
export AUTH_AUDIENCE="paper-trail-api"
```

Clients send the JWT in the `Authorization` header:

```http
POST /v1/chat HTTP/1.1
Authorization: Bearer <jwt>
Content-Type: application/json
```

Missing or non-Bearer headers return `401` with `{"detail": "Not authenticated"}` and `WWW-Authenticate: Bearer`. Invalid, expired, unverifiable, or unconfigured-verifier requests return `401` with `{"detail": "Invalid authentication credentials"}` and `WWW-Authenticate: Bearer` without exposing token contents, secrets, or underlying verification errors.

## Relationship to `neon.ts` (`auth: false`)

The repository's [`neon.ts`](../neon.ts) declares `auth: false`, meaning Neon Auth is not currently provisioned on the Neon project by default. Paper Trail's authentication layer is provider-agnostic and works with any standard OIDC/JWT identity provider:

- **External OIDC provider** (Auth0, Clerk, Okta, Cognito, Entra ID, Google, etc.): keep `auth: false` in `neon.ts` and point `AUTH_JWKS_URL`, `AUTH_ISSUER`, and `AUTH_AUDIENCE` at your identity provider's OIDC metadata.
- **Neon Auth**: if you later enable `auth: true` in `neon.ts`, configure `AUTH_JWKS_URL` (and `AUTH_ISSUER` / `AUTH_AUDIENCE`) to point at the Neon Auth JWKS endpoint for the target branch without changing application code.

## Conversation Ownership and Unowned Legacy Rows

Alembic revision `002` (`migrations/versions/002_conversation_ownership.py`) adds:

- Nullable `owner_id TEXT NULL` to `conversation_turns`
- Check constraint `ck_conversation_turns_owner_id_non_blank` (`owner_id IS NULL OR length(trim(owner_id)) > 0`)
- Composite index `ix_conversation_turns_owner_conversation` on `(owner_id, conversation_id)`

### Cross-User Isolation

- New conversations persist `owner_id = current_user.subject` on turn `0` and every subsequent turn.
- Reads filter by `WHERE conversation_id = %s AND owner_id = %s`.
- Follow-up appends (`turn_number > 0`) execute an atomic `INSERT ... SELECT ... WHERE EXISTS (SELECT 1 FROM conversation_turns WHERE conversation_id = %s AND owner_id = %s) ON CONFLICT (conversation_id, turn_number) DO NOTHING`.
- Requesting another user's `conversation_id` returns `404 Conversation not found` without calling the model or revealing whether the ID exists.

### Quarantine of Pre-Existing Unowned Rows (`owner_id IS NULL`)

`owner_id` is intentionally nullable so pre-existing rows created before authentication was introduced survive migration `002` intact without guessing ownership:

- Because SQL equality (`owner_id = %s`) never matches `NULL`, authenticated users cannot read or append to any conversation whose turns have `owner_id IS NULL`.
- Attempting to continue a legacy `conversation_id` returns `404 Conversation not found` and leaves the underlying rows untouched.
- Operators can inspect, archive, delete, or explicitly backfill quarantined rows out-of-band using direct SQL against `DATABASE_URL_UNPOOLED`:

```sql
-- Count quarantined legacy rows
SELECT COUNT(*) AS legacy_turns, COUNT(DISTINCT conversation_id) AS legacy_conversations
FROM conversation_turns
WHERE owner_id IS NULL;
```
