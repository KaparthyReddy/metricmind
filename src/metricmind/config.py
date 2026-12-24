"""Settings, read from environment variables (prefix METRICMIND_) and an optional .env file."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="METRICMIND_", env_file=".env", extra="ignore")

    # ---- paths ----
    var_dir: Path = Path("var")
    catalog_path: Path = Path("semantic/catalog.yaml")
    policies_path: Path = Path("semantic/policies.yaml")
    docs_dir: Path = Path("data/docs")

    # ---- queries ----
    max_rows: int = 1000
    query_timeout_s: float = 20.0

    # ---- LLM ----
    llm_backend: Literal["heuristic", "ollama"] = "heuristic"
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b-instruct"
    llm_timeout_s: float = 120.0
    llm_temperature: float = 0.0

    # ---- embeddings and vector store ----
    embed_backend: Literal["hash", "ollama"] = "hash"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 1024                      # dimension of the hash embedder
    vector_backend: Literal["local", "pgvector"] = "local"
    pg_dsn: str = "postgresql://metricmind:metricmind@localhost:5432/metricmind"

    # ---- forecasting ----
    forecast_url: Optional[str] = None        # None = run the model in-process
    model_dir: Path = Path("var/models")
    forecast_enabled: bool = True
    forecast_history_days: int = 730
    forecast_api_key: Optional[str] = None

    # ---- AWS (endpoint set = LocalStack) ----
    aws_endpoint_url: Optional[str] = None
    aws_region: str = "us-east-1"
    s3_lake_bucket: str = "metricmind-lake"
    s3_docs_bucket: str = "metricmind-docs"
    s3_models_bucket: str = "metricmind-models"
    ddb_audit_table: str = "metricmind-audit"
    ddb_memory_table: str = "metricmind-memory"
    sqs_ingest_queue: str = "metricmind-ingest"

    # ---- API ----
    api_keys: dict[str, str] = Field(default_factory=lambda: {
        "dev-analyst-key": "analyst",
        "dev-exec-key": "exec",
        "dev-emea-key": "regional_manager_emea",
        "dev-admin-key": "admin",
    })
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    
    # ---- agents ----
    agent_max_steps: int = 8
    agent_max_repairs: int = 2
    agent_timeout_s: float = 90.0
    llm_fallback: bool = True                  # if the model fails or is rejected, fall back to the heuristics
    doc_min_dense: float = 0.30                # a passage counts as relevant above this cosine similarity ...
    doc_min_bm25: float = 5.0                  # ... or above this BM25 score (use ~0.55 for the ollama embedder)
    memory_backend: Literal["memory", "file", "dynamodb"] = "file"
    memory_turns: int = 6
    agent_llm_mode: Literal["auto", "always", "never"] = "auto"   # auto: ask the model only when the rules find no metric
    agent_llm_summary: bool = True
    agent_max_question_chars: int = 2000

    @property
    def warehouse_path(self) -> Path:
        return self.var_dir / "warehouse.duckdb"

    @property
    def index_dir(self) -> Path:
        return self.var_dir / "index"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
