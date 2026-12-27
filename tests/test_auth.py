import asyncio
import base64
import hashlib
import hmac
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm
from psycopg import IntegrityError, connect
from pydantic import AnyHttpUrl, SecretStr, ValidationError

from paper_trail.auth import (
    AuthenticatedUser,
    AuthenticationError,
    JWTTokenVerifier,
    get_token_verifier,
)
from paper_trail.config import Settings, get_settings
from paper_trail.conversations.postgres_repository import PostgresConversationRepository
from paper_trail.conversations.repository import ConversationRepository, ConversationTurn
from paper_trail.dependencies import get_ai_client
from paper_trail.integrations.llm.schema import ChatMessage
from tests.conftest import TEST_JWT_SECRET, make_auth_headers, make_jwt
from tests.sqlite_repository import SQLiteConversationRepository


class _StubAIClient:
    def __init__(self) -> None:
        self.calls: list[tuple[list[ChatMessage], str]] = []

    async def chat(self, messages: list[ChatMessage], *, model: str) -> str:
        self.calls.append((list(messages), model))
        return f"Reply #{len(self.calls)} to: {messages[-1]['content']}"


def _generate_rsa_keypair() -> tuple[rsa.RSAPrivateKey, rsa.RSAPublicKey]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


def _rsa_public_jwk(public_key: rsa.RSAPublicKey, kid: str) -> jwt.PyJWK:
    jwk_data = json.loads(RSAAlgorithm.to_jwk(public_key))
    jwk_data["kid"] = kid
    return jwt.PyJWK.from_dict(jwk_data)


def _insert_legacy_unowned_turn(
    repository: ConversationRepository,
    conversation_id: UUID,
    turn_number: int = 0,
    user_message: str = "Legacy question",
    assistant_reply: str = "Legacy answer",
) -> None:
    if isinstance(repository, SQLiteConversationRepository):
        with closing(sqlite3.connect(repository.path)) as connection, connection:
            connection.execute(
                """
                INSERT INTO conversation_turns (conversation_id, turn_number, owner_id, user_message, assistant_reply)
                VALUES (?, ?, NULL, ?, ?)
                """,
                (str(conversation_id), turn_number, user_message, assistant_reply),
            )
        return
    if isinstance(repository, PostgresConversationRepository):
        with connect(repository.database_url, autocommit=True) as connection:
            connection.execute(
                """
                INSERT INTO conversation_turns (conversation_id, turn_number, owner_id, user_message, assistant_reply)
                VALUES (%s, %s, NULL, %s, %s)
                """,
                (conversation_id, turn_number, user_message.encode(), assistant_reply.encode()),
            )
        return
    raise AssertionError(f"Unsupported repository type: {type(repository)!r}")


def _fetch_raw_rows(
    repository: ConversationRepository, conversation_id: UUID
) -> list[tuple[int, str | None, str, str]]:
    if isinstance(repository, SQLiteConversationRepository):
        with closing(sqlite3.connect(repository.path)) as connection:
            rows = connection.execute(
                """
                SELECT turn_number, owner_id, user_message, assistant_reply
                FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY turn_number
                """,
                (str(conversation_id),),
            ).fetchall()
        return [(row[0], row[1], row[2], row[3]) for row in rows]
    if isinstance(repository, PostgresConversationRepository):
        with connect(repository.database_url, autocommit=True) as connection:
            rows = connection.execute(
                """
                SELECT turn_number, owner_id, user_message, assistant_reply
                FROM conversation_turns
                WHERE conversation_id = %s
                ORDER BY turn_number
                """,
                (conversation_id,),
            ).fetchall()
        return [(row[0], row[1], row[2].decode(), row[3].decode()) for row in rows]
    raise AssertionError(f"Unsupported repository type: {type(repository)!r}")


def _make_unsigned_none_jwt(subject: str = "user-a") -> str:
    header = base64.urlsafe_b64encode(json.dumps({"alg": "none", "typ": "JWT"}).encode()).rstrip(b"=").decode()
    payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {
                    "sub": subject,
                    "exp": int((datetime.now(UTC) + timedelta(minutes=5)).timestamp()),
                }
            ).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    return f"{header}.{payload}."


def test_settings_auth_validation_and_secret_redaction() -> None:
    secret_settings = Settings(
        database_url=SecretStr("postgresql://unused"),
        auth_jwt_secret=SecretStr("super-secret-signing-key-32-bytes"),
        _env_file=None,  # type: ignore[call-arg]
    )
    assert secret_settings.auth_algorithms == ("HS256",)
    assert "super-secret-signing-key" not in repr(secret_settings)

    jwks_settings = Settings(
        database_url=SecretStr("postgresql://unused"),
        auth_jwks_url=AnyHttpUrl("https://idp.example.com/.well-known/jwks.json"),
        _env_file=None,  # type: ignore[call-arg]
    )
    assert jwks_settings.auth_algorithms == ("RS256", "ES256")

    explicit_unconfigured = Settings(
        database_url=SecretStr("postgresql://unused"),
        auth_algorithms=("HS256",),
        _env_file=None,  # type: ignore[call-arg]
    )
    assert explicit_unconfigured.auth_algorithms == ("HS256",)

    # Blank secret is rejected without leaking input.
    with pytest.raises(ValidationError):
        Settings(
            database_url=SecretStr("postgresql://unused"),
            auth_jwt_secret=SecretStr("   "),
            _env_file=None,  # type: ignore[call-arg]
        )

    # Configuring both JWKS and secret is rejected.
    with pytest.raises(ValidationError):
        Settings(
            database_url=SecretStr("postgresql://unused"),
            auth_jwks_url=AnyHttpUrl("https://idp.example.com/.well-known/jwks.json"),
            auth_jwt_secret=SecretStr(TEST_JWT_SECRET),
            _env_file=None,  # type: ignore[call-arg]
        )

    # Algorithm confusion prevention: JWKS cannot use HS* or none; secret cannot use RS*/ES* or none.
    for bad_jwks_algs in (("HS256",), ("RS256", "HS256"), ("none",), ()):
        with pytest.raises(ValidationError):
            Settings(
                database_url=SecretStr("postgresql://unused"),
                auth_jwks_url=AnyHttpUrl("https://idp.example.com/.well-known/jwks.json"),
                auth_algorithms=bad_jwks_algs,
                _env_file=None,  # type: ignore[call-arg]
            )

    for bad_secret_algs in (("RS256",), ("HS256", "ES256"), ("none",), ()):
        with pytest.raises(ValidationError):
            Settings(
                database_url=SecretStr("postgresql://unused"),
                auth_jwt_secret=SecretStr(TEST_JWT_SECRET),
                auth_algorithms=bad_secret_algs,
                _env_file=None,  # type: ignore[call-arg]
            )

    for bad_unconfigured_algs in (("none",), ("UNKNOWN",), ()):
        with pytest.raises(ValidationError):
            Settings(
                database_url=SecretStr("postgresql://unused"),
                auth_algorithms=bad_unconfigured_algs,
                _env_file=None,  # type: ignore[call-arg]
            )


def test_jwt_verifier_constructor_guards_and_repr() -> None:
    secret_verifier = JWTTokenVerifier(jwt_secret=TEST_JWT_SECRET)
    assert TEST_JWT_SECRET not in repr(secret_verifier)
    assert "mode='secret'" in repr(secret_verifier)

    jwks_verifier = JWTTokenVerifier(jwks_url="https://idp.example.com/.well-known/jwks.json")
    assert "mode='jwks'" in repr(jwks_verifier)

    unconfigured = JWTTokenVerifier()
    assert "mode='unconfigured'" in repr(unconfigured)
    with pytest.raises(AuthenticationError):
        unconfigured.verify(make_jwt())

    with pytest.raises(ValueError, match="not both"):
        JWTTokenVerifier(jwks_url="https://idp.example.com/.well-known/jwks.json", jwt_secret=TEST_JWT_SECRET)

    with pytest.raises(ValueError, match="blank"):
        JWTTokenVerifier(jwt_secret="   ")

    with pytest.raises(ValueError, match="asymmetric"):
        JWTTokenVerifier(jwks_url="https://idp.example.com/.well-known/jwks.json", algorithms=("HS256",))

    with pytest.raises(ValueError, match="symmetric"):
        JWTTokenVerifier(jwt_secret=TEST_JWT_SECRET, algorithms=("RS256",))


def test_jwt_verifier_hs256_claims_and_errors() -> None:
    verifier = JWTTokenVerifier(
        jwt_secret=TEST_JWT_SECRET,
        issuer="https://issuer.example.com",
        audience="paper-trail-api",
    )

    valid_token = make_jwt(
        subject="user-123",
        issuer="https://issuer.example.com",
        audience="paper-trail-api",
    )
    assert verifier.verify(valid_token) == AuthenticatedUser(
        subject="user-123",
        issuer="https://issuer.example.com",
    )

    # Empty, whitespace, malformed, unsigned alg=none, wrong alg, missing claims, wrong iss/aud.
    invalid_tokens = [
        "",
        "   ",
        "not-a-jwt",
        _make_unsigned_none_jwt(),
        make_jwt(subject="user-123", secret="wrong-secret-key-at-least-32-bytes-long"),
        make_jwt(subject="user-123", expires_in_seconds=-60),
        make_jwt(subject="user-123", expires_in_seconds=None),
        make_jwt(subject=None),
        make_jwt(subject="   "),
        make_jwt(subject="user-123", issuer="https://wrong.example.com", audience="paper-trail-api"),
        make_jwt(subject="user-123", issuer="https://issuer.example.com", audience="wrong-aud"),
        make_jwt(
            subject="user-123",
            secret=TEST_JWT_SECRET * 2,
            algorithm="HS512",
            issuer="https://issuer.example.com",
            audience="paper-trail-api",
        ),
    ]
    for token in invalid_tokens:
        with pytest.raises(AuthenticationError):
            verifier.verify(token)


def test_jwt_verifier_rs256_jwks_and_alg_confusion_protection() -> None:
    private_key, public_key = _generate_rsa_keypair()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    lookup_calls: list[str | bytes] = []
    public_jwk = _rsa_public_jwk(public_key, "rsa-key-1")

    class _StubJWKClient(jwt.PyJWKClient):
        def __init__(self) -> None:
            super().__init__("https://idp.example.com/.well-known/jwks.json")

        def get_signing_key_from_jwt(self, token: str | bytes) -> jwt.PyJWK:
            lookup_calls.append(token)
            header = jwt.get_unverified_header(token)
            if header.get("kid") != "rsa-key-1":
                raise jwt.PyJWKClientError("Signing key not found")
            return public_jwk

    verifier = JWTTokenVerifier(
        jwk_client=_StubJWKClient(),
        issuer="https://idp.example.com",
        audience="paper-trail",
        algorithms=("RS256",),
    )

    rs256_token = make_jwt(
        subject="oidc-user-42",
        secret=private_pem,
        algorithm="RS256",
        issuer="https://idp.example.com",
        audience="paper-trail",
        headers={"kid": "rsa-key-1"},
    )
    assert verifier.verify(rs256_token) == AuthenticatedUser(
        subject="oidc-user-42",
        issuer="https://idp.example.com",
    )
    assert len(lookup_calls) == 1

    # Algorithm confusion attack: HS256 token signed with RSA public key PEM must be rejected before JWKS lookup.
    confused_header = (
        base64.urlsafe_b64encode(json.dumps({"alg": "HS256", "typ": "JWT", "kid": "rsa-key-1"}).encode())
        .rstrip(b"=")
        .decode()
    )
    confused_payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {
                    "sub": "attacker",
                    "iss": "https://idp.example.com",
                    "aud": "paper-trail",
                    "exp": int((datetime.now(UTC) + timedelta(minutes=5)).timestamp()),
                }
            ).encode()
        )
        .rstrip(b"=")
        .decode()
    )
    signing_input = f"{confused_header}.{confused_payload}".encode()
    confused_sig = (
        base64.urlsafe_b64encode(hmac.new(public_pem, signing_input, hashlib.sha256).digest()).rstrip(b"=").decode()
    )
    confused_token = f"{confused_header}.{confused_payload}.{confused_sig}"
    with pytest.raises(AuthenticationError):
        verifier.verify(confused_token)
    assert len(lookup_calls) == 1

    # Unknown kid triggers PyJWKClientError -> AuthenticationError.
    unknown_kid_token = make_jwt(
        subject="oidc-user-42",
        secret=private_pem,
        algorithm="RS256",
        issuer="https://idp.example.com",
        audience="paper-trail",
        headers={"kid": "unknown-kid"},
    )
    with pytest.raises(AuthenticationError):
        verifier.verify(unknown_kid_token)


def test_http_auth_rejects_missing_invalid_and_unconfigured_without_leaking(
    sqlite_api: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {"msg": "Hello", "model": "test-model"}

    with TestClient(sqlite_api) as client:
        # Healthcheck stays public.
        assert client.get("/health").status_code == 200

        # Missing or non-Bearer Authorization header -> 401 Not authenticated.
        for headers in (
            {},
            {"Authorization": "Basic dXNlcjpwYXNz"},
            {"Authorization": "Bearer   "},
        ):
            response = client.post("/v1/chat", json=payload, headers=headers)
            assert response.status_code == 401
            assert response.json() == {"detail": "Not authenticated"}
            assert response.headers.get("www-authenticate") == "Bearer"

        # Invalid/expired/tampered/bad-sub/alg-none tokens -> 401 Invalid authentication credentials.
        bad_tokens = [
            "malformed.token.value",
            make_jwt(subject="user-a", expires_in_seconds=-30),
            make_jwt(subject="user-a", secret="another-secret-key-at-least-32-bytes"),
            make_jwt(subject=None),
            make_jwt(subject="   "),
            _make_unsigned_none_jwt(),
        ]
        for bad_token in bad_tokens:
            response = client.post("/v1/chat", json=payload, headers={"Authorization": f"Bearer {bad_token}"})
            assert response.status_code == 401
            assert response.json() == {"detail": "Invalid authentication credentials"}
            assert response.headers.get("www-authenticate") == "Bearer"
            assert bad_token not in response.text
            assert TEST_JWT_SECRET not in response.text

    # Issuer / audience mismatch over HTTP.
    monkeypatch.setenv("AUTH_ISSUER", "https://expected-issuer.example")
    monkeypatch.setenv("AUTH_AUDIENCE", "expected-audience")
    get_settings.cache_clear()
    with TestClient(sqlite_api) as client:
        wrong_iss = client.post(
            "/v1/chat",
            json=payload,
            headers=make_auth_headers("user-a", issuer="https://other.example", audience="expected-audience"),
        )
        assert wrong_iss.status_code == 401
        assert wrong_iss.json() == {"detail": "Invalid authentication credentials"}

        wrong_aud = client.post(
            "/v1/chat",
            json=payload,
            headers=make_auth_headers("user-a", issuer="https://expected-issuer.example", audience="other-aud"),
        )
        assert wrong_aud.status_code == 401
        assert wrong_aud.json() == {"detail": "Invalid authentication credentials"}

    # Fail-closed when neither AUTH_JWT_SECRET nor AUTH_JWKS_URL is configured.
    monkeypatch.delenv("AUTH_JWT_SECRET", raising=False)
    monkeypatch.delenv("AUTH_JWKS_URL", raising=False)
    monkeypatch.delenv("AUTH_ISSUER", raising=False)
    monkeypatch.delenv("AUTH_AUDIENCE", raising=False)
    get_settings.cache_clear()
    with TestClient(sqlite_api) as client:
        response = client.post("/v1/chat", json=payload, headers=make_auth_headers("user-a"))
        assert response.status_code == 401
        assert response.json() == {"detail": "Invalid authentication credentials"}
        assert response.headers.get("www-authenticate") == "Bearer"


def test_http_rs256_jwks_end_to_end(sqlite_api: FastAPI, monkeypatch: pytest.MonkeyPatch) -> None:
    private_key, public_key = _generate_rsa_keypair()
    private_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    stub_ai = _StubAIClient()
    public_jwk = _rsa_public_jwk(public_key, "k1")

    class _StubJWKClient(jwt.PyJWKClient):
        def __init__(self) -> None:
            super().__init__("https://idp.example.com/.well-known/jwks.json")

        def get_signing_key_from_jwt(self, token: str | bytes) -> jwt.PyJWK:
            return public_jwk

    verifier = JWTTokenVerifier(jwk_client=_StubJWKClient(), algorithms=("RS256",))
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_token_verifier, lambda: verifier)
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, lambda: stub_ai)

    token = make_jwt(subject="rs256-user", secret=private_pem, algorithm="RS256", headers={"kid": "k1"})
    with TestClient(sqlite_api) as client:
        response = client.post(
            "/v1/chat",
            json={"msg": "Summarize Q4 filing", "model": "test-model"},
            headers={"Authorization": f"Bearer {token}"},
        )
    assert response.status_code == 200
    assert response.json()["reply"] == "Reply #1 to: Summarize Q4 filing"


def test_http_cross_user_and_legacy_isolation(
    sqlite_api: FastAPI,
    sqlite_repository: SQLiteConversationRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub_ai = _StubAIClient()
    monkeypatch.setitem(sqlite_api.dependency_overrides, get_ai_client, lambda: stub_ai)

    legacy_id = uuid4()
    _insert_legacy_unowned_turn(sqlite_repository, legacy_id, 0, "Legacy Q", "Legacy A")

    headers_a = make_auth_headers("user-a")
    headers_b = make_auth_headers("user-b")

    with TestClient(sqlite_api) as client:
        # User A starts and continues a conversation.
        first = client.post("/v1/chat", json={"msg": "User A turn 0", "model": "test-model"}, headers=headers_a)
        assert first.status_code == 200
        conversation_id = first.json()["conversation_id"]

        second = client.post(
            "/v1/chat",
            json={"msg": "User A turn 1", "model": "test-model", "conversation_id": conversation_id},
            headers=headers_a,
        )
        assert second.status_code == 200
        assert len(stub_ai.calls) == 2

        # User B attempting to access User A's exact conversation_id gets 404 and does not trigger the LLM.
        hijack = client.post(
            "/v1/chat",
            json={"msg": "User B intrusion", "model": "test-model", "conversation_id": conversation_id},
            headers=headers_b,
        )
        assert hijack.status_code == 404
        assert hijack.json() == {"detail": "Conversation not found"}
        assert len(stub_ai.calls) == 2

        # Neither User A nor User B can access a legacy unowned conversation.
        for headers in (headers_a, headers_b):
            legacy_attempt = client.post(
                "/v1/chat",
                json={"msg": "Access legacy", "model": "test-model", "conversation_id": str(legacy_id)},
                headers=headers,
            )
            assert legacy_attempt.status_code == 404
            assert legacy_attempt.json() == {"detail": "Conversation not found"}
        assert len(stub_ai.calls) == 2

        # User A's conversation remains completely intact and usable.
        third = client.post(
            "/v1/chat",
            json={"msg": "User A turn 2", "model": "test-model", "conversation_id": conversation_id},
            headers=headers_a,
        )
        assert third.status_code == 200
        assert len(stub_ai.calls) == 3

    assert _fetch_raw_rows(sqlite_repository, legacy_id) == [(0, None, "Legacy Q", "Legacy A")]
    assert asyncio.run(sqlite_repository.get_turns(UUID(conversation_id), "user-b")) == []
    assert [t.number for t in asyncio.run(sqlite_repository.get_turns(UUID(conversation_id), "user-a"))] == [1, 2]


@pytest.mark.anyio
async def test_repository_cross_user_isolation(repository: ConversationRepository) -> None:
    conversation_id = uuid4()
    assert await repository.append_turn(conversation_id, "user-a", 0, "A0", "R0")
    assert await repository.append_turn(conversation_id, "user-a", 1, "A1", "R1")

    # User B cannot read or append (neither turn 0 nor subsequent turns) to User A's conversation.
    assert await repository.get_turns(conversation_id, "user-b") == []
    assert not await repository.append_turn(conversation_id, "user-b", 0, "B0", "BR0")
    assert not await repository.append_turn(conversation_id, "user-b", 2, "B2", "BR2")

    # User A's turns remain intact and unmodified.
    assert await repository.get_turns(conversation_id, "user-a") == [
        ConversationTurn(0, "A0", "R0"),
        ConversationTurn(1, "A1", "R1"),
    ]


@pytest.mark.anyio
async def test_repository_legacy_unowned_isolation(repository: ConversationRepository) -> None:
    legacy_id = uuid4()
    _insert_legacy_unowned_turn(repository, legacy_id, 0, "Old question", "Old answer")

    for user in ("user-a", "user-b"):
        assert await repository.get_turns(legacy_id, user) == []
        assert not await repository.append_turn(legacy_id, user, 0, "Overwrite", "Denied")
        assert not await repository.append_turn(legacy_id, user, 1, "Append", "Denied")

    # Legacy row remains completely untouched.
    assert _fetch_raw_rows(repository, legacy_id) == [(0, None, "Old question", "Old answer")]


@pytest.mark.anyio
async def test_repository_rejects_blank_owner_id_via_db_constraint(repository: ConversationRepository) -> None:
    conversation_id = uuid4()
    with pytest.raises((sqlite3.IntegrityError, IntegrityError)):
        await repository.append_turn(conversation_id, "   ", 0, "Blank owner", "Denied")
