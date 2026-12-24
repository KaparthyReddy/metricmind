"""Builds a ready-to-use Agent from the settings."""
from __future__ import annotations

from ..config import Settings, get_settings
from ..errors import CatalogError
from ..governance import Guard, build_guard
from ..governance.docs_guard import DocsGuard
from ..llm import LLM, get_llm
from ..retrieval import open_index_if_exists
from .agent import Agent
from .memory import FileMemoryStore, InMemoryStore, MemoryStore, SessionMemory
from .ports import ForecastProvider


def build_agent(settings: Settings | None = None, *, guard: Guard | None = None, llm: LLM | None = None,
                forecaster: ForecastProvider | None = None, memory_store: MemoryStore | None = None) -> Agent:
    s = settings or get_settings()
    guard = guard or build_guard(s)
    index = open_index_if_exists(s)
    docs = DocsGuard(index=index, policies=guard.policies, audit=guard.audit) if index else None
    if llm is None:
        llm = get_llm(s)
    if memory_store is None:
        if s.memory_backend == "memory":
            memory_store = InMemoryStore()
        elif s.memory_backend == "file":
            memory_store = FileMemoryStore(s.var_dir / "memory")
        else:
            raise CatalogError("the dynamodb memory backend arrives with the AWS adapters; use 'file' or 'memory'")
    if forecaster is None and s.forecast_enabled:
        from ..forecast import build_forecaster
        forecaster = build_forecaster(s, guard)
    return Agent(guard=guard, catalog=guard.catalog, docs=docs, settings=s, llm=llm, forecaster=forecaster,
                 memory=SessionMemory(memory_store, max_turns=s.memory_turns))
