from functools import lru_cache
from pathlib import Path

from pydantic import AnyHttpUrl, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    conversation_db_path: Path = Path("db.sqlite3")
    history_turn_limit: int = Field(default=20, gt=0)
    llm_timeout_seconds: float = Field(default=60, gt=0, allow_inf_nan=False)
    llm_max_retries: int = Field(default=0, ge=0)

    provider_url: AnyHttpUrl = AnyHttpUrl("http://localhost:11434/v1")
    provider_key: SecretStr = SecretStr("provider_key")


@lru_cache
def get_settings() -> Settings:
    return Settings()
