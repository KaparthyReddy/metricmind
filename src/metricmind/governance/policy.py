"""Roles and policies, loaded from semantic/policies.yaml."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError
from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

from ..catalog import Catalog
from ..errors import AccessDenied, CatalogError
from ..warehouse import Warehouse

DOC_CLASSES = ("public", "internal", "restricted")
_IDENT = re.compile(r"^[a-z_][a-z0-9_]*$")


class Defaults(BaseModel):
    max_rows: int = 1000
    max_joins: int = 8
    max_subquery_depth: int = 4
    max_sql_chars: int = 6000
    max_nodes: int = 3000


class RolePolicy(BaseModel):
    description: str = ""
    tables: list[str] = Field(default_factory=lambda: ["*"])
    metrics: list[str] = Field(default_factory=lambda: ["*"])
    dimensions: list[str] = Field(default_factory=lambda: ["*"])
    pii: bool = False
    certified_only: bool = False
    allow_sql: bool = True
    max_rows: int | None = None
    row_filters: dict[str, str] = Field(default_factory=dict)
    doc_access: list[str] = Field(default_factory=lambda: ["public", "internal"])

    def allows_table(self, name: str) -> bool:
        return "*" in self.tables or name in self.tables


@dataclass(frozen=True)
class Principal:
    user: str
    role: str


def parse_predicate(pred: str) -> exp.Expression:
    """Parse a row-filter predicate; it must be a plain condition, nothing else."""
    try:
        tree = parse_one(f"SELECT 1 WHERE {pred}", read="duckdb")
    except SqlglotError as e:
        raise CatalogError(f"cannot parse row filter '{pred}': {e}") from e
    where = tree.args.get("where") if isinstance(tree, exp.Select) else None
    if where is None or tree.args.get("from") is not None:
        raise CatalogError(f"row filter '{pred}' must be a single condition")
    return where.this


class Policies:
    def __init__(self, defaults: Defaults, roles: dict[str, RolePolicy]) -> None:
        self.defaults = defaults
        self.roles = roles

    @classmethod
    def from_dict(cls, raw: Any) -> "Policies":
        if not isinstance(raw, dict):
            raise CatalogError("the policies file must be a YAML mapping")
        try:
            defaults = Defaults(**(raw.get("defaults") or {}))
            roles = {str(n): RolePolicy(**(b or {})) for n, b in (raw.get("roles") or {}).items()}
        except (ValidationError, TypeError) as e:
            raise CatalogError(f"invalid policies: {e}") from e
        if not roles:
            raise CatalogError("no roles are defined")
        return cls(defaults, roles)

    def role(self, name: str) -> RolePolicy:
        r = self.roles.get(name)
        if r is None:
            raise AccessDenied(f"unknown role '{name}'", suggestions=sorted(self.roles))
        return r

    def max_rows(self, name: str) -> int:
        return self.role(name).max_rows or self.defaults.max_rows

    def validate(self, catalog: Catalog) -> list[str]:
        """Static checks against the catalog. (Row filters are also run against the warehouse by
        check_policies_against_warehouse.)"""
        problems: list[str] = []
        governed = set(catalog.tables)

        for name, r in self.roles.items():
            where = f"role '{name}'"
            for t in r.tables:
                if t != "*" and t not in governed:
                    problems.append(f"{where}: unknown table '{t}'")
            if "*" in r.tables and len(r.tables) > 1:
                problems.append(f"{where}: '*' cannot be combined with table names")
            for m in r.metrics:
                if m != "*" and catalog.find_metric(m) is None:
                    problems.append(f"{where}: unknown metric '{m}'")
            for d in r.dimensions:
                if d != "*" and catalog.find_dimension(d) is None:
                    problems.append(f"{where}: unknown dimension '{d}'")
            for c in r.doc_access:
                if c not in DOC_CLASSES:
                    problems.append(f"{where}: unknown document class '{c}' (use {', '.join(DOC_CLASSES)})")

            allowed = governed if "*" in r.tables else set(r.tables) & governed
            for t, pred in r.row_filters.items():
                if t not in governed:
                    problems.append(f"{where}: row filter on unknown table '{t}'")
                    continue
                if t not in allowed:
                    problems.append(f"{where}: row filter on table '{t}', which the role cannot read")
                try:
                    tree = parse_predicate(pred)
                except CatalogError as e:
                    problems.append(f"{where}: {e.message}")
                    continue
                for tb in tree.find_all(exp.Table):
                    if tb.name.lower() not in allowed:
                        problems.append(f"{where}: the filter of '{t}' reads table '{tb.name}', which the role cannot read")
            if r.row_filters:
                for t in sorted(allowed):
                    if t.startswith("fact_") and t not in r.row_filters:
                        problems.append(f"{where}: fact table '{t}' is readable without a row filter, "
                                        f"although other tables of the role are filtered")
        return problems


def load_policies(path: str | Path) -> Policies:
    p = Path(path)
    if not p.exists():
        raise CatalogError(f"policies file not found: {p}")
    return Policies.from_dict(yaml.safe_load(p.read_text(encoding="utf-8")) or {})


def check_policies_against_warehouse(policies: Policies, wh: Warehouse) -> list[str]:
    """Run every row filter against the real warehouse (catches wrong column names)."""
    problems: list[str] = []
    for name, r in policies.roles.items():
        for t, pred in r.row_filters.items():
            if not _IDENT.match(t):
                problems.append(f"role '{name}': bad table name '{t}'")
                continue
            try:
                wh.execute(f"SELECT COUNT(*) FROM (SELECT * FROM {t} WHERE {pred}) AS q")
            except Exception as e:  # noqa: BLE001
                problems.append(f"role '{name}': the row filter of '{t}' does not run: {e}")
    return problems
