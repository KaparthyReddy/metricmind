"""The Catalog: loading, validation, name resolution and lookups."""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError
from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

from ..errors import CatalogError, InvalidQuery, UnknownDimension, UnknownMetric
from .models import GRAINS, DimensionDef, EntityDef, MetricDef, TableDef

_IDENT = re.compile(r"^[a-z][a-z0-9_]*$")
_ARITH = (exp.Add, exp.Sub, exp.Mul, exp.Div, exp.Neg, exp.Paren, exp.Literal, exp.Column, exp.Identifier)


def norm(text: str) -> str:
    """Normalise a name for matching: lower case, punctuation and underscores become spaces."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


@lru_cache(maxsize=None)
def parse_fragment(expr: str) -> exp.Expression:
    """Parse one SQL expression (DuckDB dialect). The result is shared: treat it as read-only."""
    try:
        tree = parse_one(f"SELECT {expr}", read="duckdb")
    except SqlglotError as e:
        raise CatalogError(f"cannot parse SQL fragment '{expr}': {e}") from e
    if not isinstance(tree, exp.Select) or len(tree.expressions) != 1:
        raise CatalogError(f"fragment '{expr}' must be a single expression")
    node = tree.expressions[0]
    if isinstance(node, exp.Alias):
        raise CatalogError(f"fragment '{expr}' must not carry an alias")
    return node


def metric_refs(expression: str) -> list[str]:
    """Names referenced by a derived-metric expression, in order of appearance."""
    seen: list[str] = []
    for col in parse_fragment(expression).find_all(exp.Column):
        if col.name not in seen:
            seen.append(col.name)
    return seen

def _restore_yaml_keys(node: Any) -> Any:
    """YAML 1.1 (PyYAML) reads an unquoted key such as `on` as the boolean True, which would silently
    break the join definitions. Turn boolean keys back into the words they were written as."""
    if isinstance(node, dict):
        return {("on" if k is True else "off" if k is False else k): _restore_yaml_keys(v)
                for k, v in node.items()}
    if isinstance(node, list):
        return [_restore_yaml_keys(x) for x in node]
    return node


class Catalog:
    def __init__(self, *, version: int, tables: dict[str, TableDef], dimensions: dict[str, DimensionDef],
                 entities: dict[str, EntityDef], metrics: dict[str, MetricDef],
                 duplicates: list[str] | None = None) -> None:
        self.version = version
        self.tables = tables
        self.dimensions = dimensions
        self.entities = entities
        self.metrics = metrics
        self._build_problems: list[str] = list(duplicates or [])
        self._metric_index = self._index(metrics, "metric")
        self._dim_index = self._index(dimensions, "dimension")

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_dict(cls, raw: Any) -> Catalog:
        if not isinstance(raw, dict):
            raise CatalogError("the catalog must be a YAML mapping")
        raw = _restore_yaml_keys(raw)
        singular = {"tables": "table", "dimensions": "dimension", "entities": "entity", "metrics": "metric"}
        dups: list[str] = []

        def build(key: str, model: Any) -> dict[str, Any]:
            out: dict[str, Any] = {}
            for item in raw.get(key) or []:
                try:
                    obj = model(**item)
                except (ValidationError, TypeError) as e:
                    raise CatalogError(f"invalid {singular[key]} definition: {e}") from e
                if obj.name in out:
                    dups.append(f"duplicate {singular[key]} name '{obj.name}'")
                out[obj.name] = obj
            return out

        cat = cls(version=int(raw.get("version", 1)),
                  tables=build("tables", TableDef), dimensions=build("dimensions", DimensionDef),
                  entities=build("entities", EntityDef), metrics=build("metrics", MetricDef),
                  duplicates=dups)
        problems = cat.validate()
        if problems:
            raise CatalogError(f"the catalog has {len(problems)} problem(s):\n - " + "\n - ".join(problems),
                               detail={"problems": problems})
        return cat

    def _index(self, items: dict[str, Any], kind: str) -> dict[str, str]:
        index: dict[str, str] = {}
        for name, item in items.items():
            for label in [name, *item.synonyms]:
                key = norm(label)
                if key in index and index[key] != name:
                    self._build_problems.append(
                        f"synonym '{label}' is used by both {kind} '{index[key]}' and '{name}'")
                index[key] = name
        return index

    # ------------------------------------------------------------------ validation
    def validate(self) -> list[str]:
        p = list(self._build_problems)

        for name in self.dimensions:
            if not _IDENT.match(name):
                p.append(f"dimension name '{name}' must match [a-z][a-z0-9_]*")
            if name in GRAINS:
                p.append(f"dimension name '{name}' is reserved for time grains")
        for name in self.metrics:
            if not _IDENT.match(name):
                p.append(f"metric name '{name}' must match [a-z][a-z0-9_]*")
            if name in self.dimensions:
                p.append(f"'{name}' is both a metric and a dimension")

        for ent in self.entities.values():
            if ent.table not in self.tables:
                p.append(f"entity '{ent.name}': unknown table '{ent.table}' (declare it under tables:)")
            aliases = {"f"}
            for j in ent.joins:
                if j.alias in aliases:
                    p.append(f"entity '{ent.name}': duplicate join alias '{j.alias}'")
                aliases.add(j.alias)
                if j.table not in self.tables:
                    p.append(f"entity '{ent.name}': unknown table '{j.table}' in join '{j.alias}'")
            for j in ent.joins:
                p += self._check_fragment_columns(f"{ent.name} join {j.alias}", j.on, aliases)
            for dname, expr in ent.dimensions.items():
                if dname not in self.dimensions:
                    p.append(f"entity '{ent.name}' binds unknown dimension '{dname}'")
                p += self._check_fragment_columns(f"{ent.name} dimension {dname}", expr, aliases)

        deps: dict[str, list[str]] = {}
        for m in self.metrics.values():
            if m.kind == "simple":
                p += self._validate_simple(m)
            else:
                p += self._validate_derived(m, deps)
        p += self._find_cycles(deps)
        return p

    def _check_fragment_columns(self, where: str, expr: str, allowed: set[str]) -> list[str]:
        out: list[str] = []
        try:
            node = parse_fragment(expr)
        except CatalogError as e:
            return [f"{where}: {e.message}"]
        for col in node.find_all(exp.Column):
            if not col.table:
                out.append(f"{where}: unqualified column '{col.name}' (write f.<column> or <alias>.<column>)")
            elif col.table not in allowed:
                out.append(f"{where}: unknown table alias '{col.table}' (known: {sorted(allowed)})")
        return out

    def _validate_simple(self, m: MetricDef) -> list[str]:
        where = f"metric '{m.name}'"
        ent = self.entities.get(m.entity or "")
        if ent is None:
            return [f"{where}: unknown entity '{m.entity}'"]
        allowed = {"f"} | {j.alias for j in ent.joins}
        out = self._check_fragment_columns(where, m.expression, allowed)
        try:
            node = parse_fragment(m.expression)
        except CatalogError:
            return out
        if not isinstance(node, exp.AggFunc):
            out.append(f"{where}: a simple metric must be a single aggregate such as SUM(f.x)")
        if node.find(exp.Window) or node.find(exp.Subquery) or node.find(exp.Select):
            out.append(f"{where}: windows and subqueries are not allowed in a metric expression")
        return out

    def _validate_derived(self, m: MetricDef, deps: dict[str, list[str]]) -> list[str]:
        where = f"metric '{m.name}'"
        if m.entity:
            return [f"{where}: a derived metric must not set an entity"]
        try:
            node = parse_fragment(m.expression)
        except CatalogError as e:
            return [f"{where}: {e.message}"]
        out: list[str] = []
        for n in node.find_all(exp.Expression):
            if not isinstance(n, _ARITH):
                out.append(f"{where}: only + - * / and parentheses are allowed, found {type(n).__name__}")
                break
        refs: list[str] = []
        for col in node.find_all(exp.Column):
            if col.table:
                out.append(f"{where}: derived metrics reference other metrics by plain name, not '{col.table}.{col.name}'")
            elif col.name not in self.metrics:
                out.append(f"{where}: unknown metric '{col.name}'")
            else:
                refs.append(col.name)
        deps[m.name] = refs
        return out

    @staticmethod
    def _find_cycles(deps: dict[str, list[str]]) -> list[str]:
        out: list[str] = []
        state: dict[str, int] = {}

        def visit(n: str, stack: list[str]) -> None:
            if state.get(n) == 2:
                return
            if state.get(n) == 1:
                out.append("metric cycle: " + " -> ".join([*stack[stack.index(n):], n]))
                return
            state[n] = 1
            for d in deps.get(n, []):
                visit(d, [*stack, n])
            state[n] = 2

        for n in deps:
            visit(n, [])
        return out

    # ------------------------------------------------------------------ lookups
    def _suggest(self, index: dict[str, str], text: str) -> list[str]:
        close = difflib.get_close_matches(norm(text), list(index), n=4, cutoff=0.55)
        names: list[str] = []
        for c in close:
            if index[c] not in names:
                names.append(index[c])
        return names

    def find_metric(self, text: str) -> MetricDef | None:
        name = self._metric_index.get(norm(text))
        return self.metrics[name] if name else None

    def metric(self, text: str) -> MetricDef:
        m = self.find_metric(text)
        if m is None:
            raise UnknownMetric(f"'{text}' is not a defined metric", suggestions=self._suggest(self._metric_index, text))
        return m

    def find_dimension(self, text: str) -> DimensionDef | None:
        name = self._dim_index.get(norm(text))
        return self.dimensions[name] if name else None

    def dimension(self, text: str) -> DimensionDef:
        d = self.find_dimension(text)
        if d is None:
            raise UnknownDimension(f"'{text}' is not a defined dimension",
                                   suggestions=self._suggest(self._dim_index, text))
        return d

    def base_metrics(self, name: str) -> list[str]:
        """The simple metrics a metric is made of (itself when simple), in dependency order."""
        m = self.metrics[name]
        if m.kind == "simple":
            return [name]
        out: list[str] = []
        for ref in metric_refs(m.expression):
            for b in self.base_metrics(ref):
                if b not in out:
                    out.append(b)
        return out

    def entities_for(self, metric_names: list[str]) -> list[str]:
        out: list[str] = []
        for n in metric_names:
            for b in self.base_metrics(n):
                e = self.metrics[b].entity or ""
                if e not in out:
                    out.append(e)
        return out

    def available_dimensions(self, metric_names: list[str]) -> list[str]:
        """Dimensions usable with ALL of the given metrics (the intersection over their entities)."""
        ents = self.entities_for(metric_names)
        if not ents:
            return []
        common = set.intersection(*[set(self.entities[e].dimensions) for e in ents])
        return [d for d in self.dimensions if d in common]

    def canonical_value(self, dimension: str, value: Any) -> str:
        """Map a user's spelling to the governed vocabulary ('emea' -> 'EMEA'); reject unknown values."""
        d = self.dimensions[dimension]
        if not d.values:
            return str(value)
        lookup = {norm(v): v for v in d.values}
        key = norm(str(value))
        if key in lookup:
            return lookup[key]
        raise InvalidQuery(f"'{value}' is not a known value of dimension '{dimension}'",
                           suggestions=difflib.get_close_matches(str(value), d.values, n=4, cutoff=0.4),
                           detail={"valid_values": d.values})

    def describe_metric(self, name: str) -> dict[str, Any]:
        m = self.metrics[name]
        return {
            "name": m.name, "description": m.description, "kind": m.kind, "unit": m.unit,
            "expression": m.expression, "synonyms": m.synonyms, "owner": m.owner,
            "certified": m.certified, "caveats": m.caveats,
            "base_metrics": self.base_metrics(name),
            "entities": self.entities_for([name]),
            "dimensions": self.available_dimensions([name]),
        }

    def prompt_context(self, max_values: int = 8) -> str:
        """Compact catalog description for LLM prompts."""
        lines = ["METRICS (name [unit, certified?]: description; usable dimensions):"]
        for m in self.metrics.values():
            flag = "certified" if m.certified else "draft"
            lines.append(f"- {m.name} [{m.unit}, {flag}]: {m.description} | dims: {', '.join(self.available_dimensions([m.name]))}")
        lines.append("\nDIMENSIONS (name: known values):")
        for d in self.dimensions.values():
            vals = ", ".join(d.values[:max_values]) + (" ..." if len(d.values) > max_values else "")
            lines.append(f"- {d.name}: {vals or 'free text'}")
        return "\n".join(lines)


def load_catalog(path: str | Path) -> Catalog:
    p = Path(path)
    if not p.exists():
        raise CatalogError(f"catalog file not found: {p}")
    return Catalog.from_dict(yaml.safe_load(p.read_text(encoding="utf-8")))
