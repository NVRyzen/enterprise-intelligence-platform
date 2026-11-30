"""Central configuration, loaded from environment variables (prefix ``EIP_``) and ``.env``."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_INSECURE_DEFAULT = "dev-insecure-change-me"
_DEMO_DEFAULT = "ChangeMe!123"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="EIP_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"

    # --- Storage -------------------------------------------------------------
    database_url: str = "sqlite+aiosqlite:///./data/eip.db"
    # Each tenant gets its own analytics database (hard tenant isolation for the SQL agent).
    analytics_db_dir: Path = Path("./data/analytics")

    # --- Security ------------------------------------------------------------
    jwt_secret: SecretStr = SecretStr(_INSECURE_DEFAULT)
    jwt_algorithm: str = "HS256"
    jwt_issuer: str = "eip"
    jwt_audience: str = "eip-api"
    access_token_ttl_minutes: int = 60
    # Fernet key (urlsafe base64, 32 bytes). Generate with scripts/init_env.py.
    encryption_key: SecretStr | None = None
    redact_pii_on_ingest: bool = True
    block_prompt_injection: bool = True

    # --- LLM ----------------------------------------------------------------------
    # Provider SDKs read their own keys: ANTHROPIC_API_KEY / OPENAI_API_KEY.
    llm_provider: Literal["anthropic", "openai"] = "anthropic"
    openai_model_primary: str = "gpt-5"
    openai_model_balanced: str = "gpt-5-mini"
    openai_model_fast: str = "gpt-5-nano"
    # Optional price overrides, USD per 1M tokens: {"model": [input, output, cached_input]}
    model_prices: dict[str, list[float]] = {}
    # Claude models
    model_primary: str = "claude-opus-5-5"
    model_balanced: str = "claude-sonnet-5-5"
    model_fast: str = "claude-haiku-5-5"
    # Server-side refusal fallbacks for Opus 5.5 / Sonnet 5.5 (beta).
    llm_enable_fallbacks: bool = True
    llm_max_retries: int = 3
    llm_timeout_seconds: float = 120.0

    # --- Retrieval -----------------------------------------------------------
    embedding_provider: Literal["fastembed", "hash"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Lower these on small instances (e.g. 8 / 1 on a 512 MB host) to cap peak memory.
    embedding_batch_size: int = 32
    embedding_threads: int | None = None
    reranker_provider: Literal["cross_encoder", "none"] = "cross_encoder"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    retrieval_top_k: int = 5
    retrieval_candidate_k: int = 30
    rrf_k: int = 60
    query_rewriting_enabled: bool = True
    chunk_max_words: int = 220
    chunk_min_words: int = 40
    chunk_breakpoint_percentile: float = 90.0

    # --- Semantic cache ------------------------------------------------------
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.95
    semantic_cache_ttl_seconds: int = 3600

    # --- Agents / guardrails -------------------------------------------------
    research_web_search_enabled: bool = False
    # Optional allowlist for web search, e.g. ["reuters.com", "sec.gov"] (empty = any site)
    research_web_allowed_domains: list[str] = []
    # Per-call fee for OpenAI's hosted web search, added to the cost ledger (check
    # OpenAI's current pricing; search-result tokens are billed separately as input).
    openai_web_search_cost_per_call: float = 0.01
    max_synthesis_attempts: int = 2
    hitl_faithfulness_threshold: float = 0.7
    hitl_sensitive_tables: list[str] = ["salaries", "payroll", "customers_pii"]
    sql_row_limit: int = 200
    mcp_servers_config: Path | None = None  # JSON file describing external MCP servers

    # --- Demo data / public deployment ------------------------------------------
    # Seed demo tenants, users and documents at startup if missing (idempotent), and
    # rebuild the per-tenant analytics DBs if their files are gone (ephemeral disks).
    seed_on_startup: bool = False
    demo_password: SecretStr = SecretStr(_DEMO_DEFAULT)
    # Show the demo-account shortcuts on the login page (password shown only if default).
    show_demo_logins: bool = True
    # Per-user cap on /query calls per UTC day (0 = unlimited). Protects LLM spend.
    daily_query_limit_per_user: int = 0

    # --- Observability -------------------------------------------------------
    otel_exporter_endpoint: str | None = None
    service_name: str = "enterprise-intelligence-platform"

    @model_validator(mode="after")
    def _normalize_database_url(self) -> Settings:
        # Hosting providers (Render, Heroku, ...) hand out postgres:// URLs; use asyncpg.
        url = self.database_url
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                self.database_url = "postgresql+asyncpg://" + url[len(prefix) :]
        return self

    @property
    def demo_password_is_default(self) -> bool:
        return self.demo_password.get_secret_value() == _DEMO_DEFAULT

    @model_validator(mode="after")
    def _check_production_secrets(self) -> Settings:
        if self.env == "prod":
            if self.jwt_secret.get_secret_value() == _INSECURE_DEFAULT:
                raise ValueError("EIP_JWT_SECRET must be set in production")
            if self.encryption_key is None:
                raise ValueError("EIP_ENCRYPTION_KEY must be set in production")
        return self


@lru_cache
def get_settings() -> Settings:
    # Export .env into the process environment so provider SDKs can read their own keys
    # (ANTHROPIC_API_KEY / OPENAI_API_KEY). Real environment variables take precedence.
    from dotenv import load_dotenv

    load_dotenv(".env", override=False)
    return Settings()
