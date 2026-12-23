from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from paper_trail.integrations.llm.schema import AIProvider


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    conversation_db_path: Path = Path("db.sqlite3")
    llm_provider: AIProvider = AIProvider.ollama

    # Ollama
    ollama_url: str = "http://localhost:11434/v1"
    ollama_key: str = "ollama"
    ollama_model: str = "ornith-1.5:9b"


@lru_cache
def get_settings() -> Settings:
    return Settings()
