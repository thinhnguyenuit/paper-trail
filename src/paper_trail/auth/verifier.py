from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self

import jwt

from paper_trail.config import (
    ASYMMETRIC_JWT_ALGORITHMS,
    DEFAULT_JWKS_ALGORITHMS,
    DEFAULT_SECRET_ALGORITHMS,
    SYMMETRIC_JWT_ALGORITHMS,
    Settings,
)


@dataclass(frozen=True, slots=True)
class AuthenticatedUser:
    subject: str
    issuer: str | None = None


class AuthenticationError(Exception):
    """Raised when a bearer token cannot be verified."""


class TokenVerifier(Protocol):
    def verify(self, token: str) -> AuthenticatedUser:
        """Verify a bearer token and return the authenticated user."""
        ...


class JWTTokenVerifier:
    def __init__(
        self,
        *,
        jwks_url: str | None = None,
        jwt_secret: str | None = None,
        issuer: str | None = None,
        audience: str | None = None,
        algorithms: Sequence[str] | None = None,
        jwk_client: jwt.PyJWKClient | None = None,
    ) -> None:
        has_jwks = jwk_client is not None or (jwks_url is not None and bool(jwks_url.strip()))
        has_secret = jwt_secret is not None

        if has_jwks and has_secret:
            raise ValueError("Configure either JWKS or a JWT secret, not both")

        self._issuer = issuer
        self._audience = audience
        self._jwk_client: jwt.PyJWKClient | None = None
        self._jwt_secret: str | None = None
        self._algorithms: tuple[str, ...] = ()

        if has_jwks:
            allowed = tuple(algorithms) if algorithms is not None else DEFAULT_JWKS_ALGORITHMS
            if not allowed or not set(allowed).issubset(ASYMMETRIC_JWT_ALGORITHMS):
                raise ValueError("JWKS verification only permits asymmetric JWT algorithms")
            if jwk_client is not None:
                self._jwk_client = jwk_client
            else:
                assert jwks_url is not None
                self._jwk_client = jwt.PyJWKClient(jwks_url)
            self._algorithms = allowed
        elif has_secret:
            assert jwt_secret is not None
            if not jwt_secret.strip():
                raise ValueError("JWT secret must not be blank")
            allowed = tuple(algorithms) if algorithms is not None else DEFAULT_SECRET_ALGORITHMS
            if not allowed or not set(allowed).issubset(SYMMETRIC_JWT_ALGORITHMS):
                raise ValueError("Secret verification only permits symmetric HMAC JWT algorithms")
            self._jwt_secret = jwt_secret
            self._algorithms = allowed

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            jwks_url=str(settings.auth_jwks_url) if settings.auth_jwks_url is not None else None,
            jwt_secret=settings.auth_jwt_secret.get_secret_value() if settings.auth_jwt_secret is not None else None,
            issuer=settings.auth_issuer,
            audience=settings.auth_audience,
            algorithms=settings.auth_algorithms,
        )

    def __repr__(self) -> str:
        mode = "jwks" if self._jwk_client is not None else "secret" if self._jwt_secret is not None else "unconfigured"
        return f"JWTTokenVerifier(mode={mode!r}, algorithms={self._algorithms!r})"

    def verify(self, token: str) -> AuthenticatedUser:
        jwk_client = self._jwk_client
        jwt_secret = self._jwt_secret
        if jwk_client is None and jwt_secret is None:
            raise AuthenticationError("Authentication is not configured")

        if not token or not token.strip():
            raise AuthenticationError("Invalid authentication credentials")

        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid authentication credentials") from exc

        algorithm = header.get("alg")
        if not isinstance(algorithm, str) or algorithm not in self._algorithms:
            raise AuthenticationError("Invalid authentication credentials")

        try:
            signing_key: Any
            if jwk_client is not None:
                signing_key = jwk_client.get_signing_key_from_jwt(token).key
            else:
                assert jwt_secret is not None
                signing_key = jwt_secret

            payload = jwt.decode(
                token,
                signing_key,
                algorithms=list(self._algorithms),
                issuer=self._issuer,
                audience=self._audience,
                options={
                    "require": ["exp", "sub"],
                    "verify_signature": True,
                    "verify_exp": True,
                    "verify_nbf": True,
                    "verify_iss": self._issuer is not None,
                    "verify_aud": self._audience is not None,
                },
            )
        except jwt.PyJWTError as exc:
            raise AuthenticationError("Invalid authentication credentials") from exc

        subject = payload.get("sub")
        if not isinstance(subject, str) or not subject.strip():
            raise AuthenticationError("Invalid authentication credentials")

        raw_issuer = payload.get("iss")
        token_issuer = raw_issuer if isinstance(raw_issuer, str) and raw_issuer.strip() else None
        return AuthenticatedUser(subject=subject, issuer=token_issuer)
