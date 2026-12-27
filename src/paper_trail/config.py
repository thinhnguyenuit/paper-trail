import json
from functools import lru_cache
from typing import Annotated, Self

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from paper_trail.conversations.context import ContextBudget

ASYMMETRIC_JWT_ALGORITHMS: frozenset[str] = frozenset(
    {"RS256", "RS384", "RS512", "PS256", "PS384", "PS512", "ES256", "ES384", "ES512", "EdDSA"}
)
SYMMETRIC_JWT_ALGORITHMS: frozenset[str] = frozenset({"HS256", "HS384", "HS512"})
DEFAULT_JWKS_ALGORITHMS: tuple[str, ...] = ("RS256", "ES256")
DEFAULT_SECRET_ALGORITHMS: tuple[str, ...] = ("HS256",)
DEFAULT_APPROVED_PROVIDER_HOSTS: tuple[str, ...] = ("localhost", "127.0.0.1")
LOOPBACK_PROVIDER_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


def _normalize_provider_host(raw: str) -> str:
    host = raw.strip().lower()
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1].strip()
    return host


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )

    database_url: SecretStr = Field(min_length=1)
    history_turn_limit: int = Field(default=20, gt=0)
    context_window_tokens: int = Field(default=8192, gt=0)
    system_instructions_token_budget: int = Field(default=512, ge=0)
    retrieved_passages_token_budget: int = Field(default=1024, ge=0)
    model_output_token_budget: int = Field(default=1024, gt=0)
    llm_timeout_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=0, ge=0)

    provider_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434/v1")
    provider_key: SecretStr = SecretStr("provider_key")
    approved_provider_hosts: Annotated[tuple[str, ...], NoDecode] = DEFAULT_APPROVED_PROVIDER_HOSTS
    require_https_for_remote_providers: bool = True
    message_retention_days: int = Field(default=30, gt=0, le=3650)

    auth_jwks_url: AnyHttpUrl | None = None
    auth_jwt_secret: SecretStr | None = None
    auth_issuer: str | None = Field(default=None, min_length=1, pattern=r"\S")
    auth_audience: str | None = Field(default=None, min_length=1, pattern=r"\S")
    auth_algorithms: tuple[str, ...] | None = None

    user_quota_requests: int = Field(default=60, gt=0)
    user_quota_window_seconds: int = Field(default=60, gt=0)
    max_concurrent_inferences: int = Field(default=8, gt=0)
    inference_queue_timeout_seconds: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    retry_after_seconds: int = Field(default=5, gt=0)
    inference_lease_ttl_seconds: int = Field(default=120, gt=0)

    @field_validator("approved_provider_hosts", mode="before")
    @classmethod
    def parse_approved_provider_hosts(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped:
            raise ValueError("approved_provider_hosts must not be empty")
        if stripped.startswith("["):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError("approved_provider_hosts must be a valid host list") from exc
        return stripped.split(",")

    @field_validator("approved_provider_hosts", mode="after")
    @classmethod
    def normalize_approved_provider_hosts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized: list[str] = []
        for item in value:
            host = _normalize_provider_host(item)
            if not host:
                raise ValueError("approved_provider_hosts must not contain empty entries")
            normalized.append(host)
        if not normalized:
            raise ValueError("approved_provider_hosts must not be empty")
        return tuple(dict.fromkeys(normalized))

    @model_validator(mode="after")
    def validate_provider_settings(self) -> Self:
        host = _normalize_provider_host(self.provider_url.host or "")
        if host not in self.approved_provider_hosts:
            raise ValueError("provider_url host is not in approved_provider_hosts")
        if (
            self.require_https_for_remote_providers
            and host not in LOOPBACK_PROVIDER_HOSTS
            and self.provider_url.scheme != "https"
        ):
            raise ValueError("Remote provider_url must use https when require_https_for_remote_providers is enabled")
        return self

    @model_validator(mode="after")
    def validate_context_budget_settings(self) -> Self:
        reserved = (
            self.system_instructions_token_budget
            + self.retrieved_passages_token_budget
            + self.model_output_token_budget
        )
        if reserved >= self.context_window_tokens:
            raise ValueError(
                "system_instructions_token_budget + retrieved_passages_token_budget + "
                "model_output_token_budget must be less than context_window_tokens"
            )
        return self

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

    @property
    def context_budget(self) -> ContextBudget:
        return ContextBudget(
            context_window_tokens=self.context_window_tokens,
            system_instructions_tokens=self.system_instructions_token_budget,
            retrieved_passages_tokens=self.retrieved_passages_token_budget,
            model_output_tokens=self.model_output_token_budget,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
