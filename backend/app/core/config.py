"""
Application configuration loaded from environment variables via pydantic-settings.
All secrets must be set in .env — never hardcoded.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "NeuroRoute"
    app_env: str = "development"
    debug: bool = True
    version: str = "0.1.0"

    # Database
    database_url: str = "sqlite+aiosqlite:///./neuroroute.db"

    # Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    # Embeddings / Vector store
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vector_store_path: str = "./storage/vector_store"
    upload_dir: str = "./storage/uploads"

    # Auth
    secret_key: str = "dev-secret-key-replace-in-production"
    access_token_expire_minutes: int = 60
    dev_mode_auth: bool = True

    # Routing / budget
    default_confidence_threshold: float = 0.70
    max_token_budget: int = 8000
    max_cost_per_request: float = 0.10
    max_execution_time_seconds: int = 60
    max_escalation_attempts: int = 2

    # CORS
    frontend_url: str = "http://localhost:3000"

    # Rate limiting
    rate_limit_inference: int = 20

    @property
    def is_gemini_available(self) -> bool:
        return bool(self.gemini_api_key)

    @property
    def is_sqlite(self) -> bool:
        return "sqlite" in self.database_url


@lru_cache()
def get_settings() -> Settings:
    return Settings()
