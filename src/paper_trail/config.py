from functools import lru_cache
from typing import Self

from pydantic import AnyHttpUrl, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ASYMMETRIC_JWT_ALGORITHMS: frozenset[str] = frozenset(
    {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA"}
)
SYMMETRIC_JWT_ALGORITHMS: frozenset[str] = frozenset({"HS256", "HS384", "HS512"})
DEFAULT_JWKS_ALGORITHMS: tuple[str, ...] = ("RS256", "ES256")
DEFAULT_SECRET_ALGORITHMS: tuple[str, ...] = ("HS256",)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )

    database_url: SecretStr = Field(min_length=1)
    history_turn_limit: int = Field(default=20, gt=0)
    llm_timeout_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=0, ge=0)

    provider_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434/v1")
    provider_key: SecretStr = SecretStr("provider_key")

    auth_jwks_url: AnyHttpUrl | None = None
    auth_jwt_secret: SecretStr | None = None
    auth_issuer: str | None = Field(default=None, min_length=1, pattern=r"\S")
    auth_audience: str | None = Field(default=None, min_length=1, pattern=r"\S")
    auth_algorithms: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def validate_auth_settings(self) -> Self:
        if self.auth_jwt_secret is not None and not self.auth_jwt_secret.get_secret_value().strip():
            raise ValueError("auth_jwt_secret must not be blank")

        if self.auth_jwks_url is not None and self.auth_jwt_secret is not None:
            raise ValueError("Configure either auth_jwks_url or auth_jwt_secret, not both")

        if self.auth_jwks_url is not None:
            algorithms = self.auth_algorithms if self.auth_algorithms is not None else DEFAULT_JWKS_ALGORITHMS
            if not algorithms or not set(algorithms).issubset(ASYMMETRIC_JWT_ALGORITHMS):
                raise ValueError("auth_jwks_url only permits asymmetric JWT algorithms")
            self.auth_algorithms = algorithms
        elif self.auth_jwt_secret is not None:
            algorithms = self.auth_algorithms if self.auth_algorithms is not None else DEFAULT_SECRET_ALGORITHMS
            if not algorithms or not set(algorithms).issubset(SYMMETRIC_JWT_ALGORITHMS):
                raise ValueError("auth_jwt_secret only permits symmetric HMAC JWT algorithms")
            self.auth_algorithms = algorithms
        elif self.auth_algorithms is not None:
            allowed = ASYMMETRIC_JWT_ALGORITHMS | SYMMETRIC_JWT_ALGORITHMS
            if not self.auth_algorithms or not set(self.auth_algorithms).issubset(allowed):
                raise ValueError("auth_algorithms contains unsupported or unsafe JWT algorithms")
        else:
            self.auth_algorithms = DEFAULT_JWKS_ALGORITHMS

        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
