"""Catalog drift check: does the catalog still match the real warehouse?"""
from __future__ import annotations

from ..warehouse import Warehouse
from .compiler import compile_query
from .core import Catalog
from .query import MetricQuery


def check_against_warehouse(catalog: Catalog, wh: Warehouse) -> list[str]:
    """Return a list of problems (empty = the catalog and the warehouse agree).

    Checks: governed tables and PII columns exist; every metric compiles and runs; every
    dimension binding runs; declared dimension values equal the values really in the data."""
    problems: list[str] = []
    existing = wh.tables()

    for t in catalog.tables.values():
        if t.name not in existing:
            problems.append(f"table '{t.name}' does not exist in the warehouse")
            continue
        cols = {c for c, _ in existing[t.name]}
        for pc in t.pii_columns:
            if pc not in cols:
                problems.append(f"table '{t.name}' has no PII column '{pc}'")

    as_of = wh.as_of()

    def run(q: MetricQuery):
        cq = compile_query(catalog, q, as_of=as_of, max_rows=500)
        return wh.execute(cq.sql, cq.params, max_rows=500, timeout_s=60)

    for m in catalog.metrics.values():
        try:
            run(MetricQuery(metrics=[m.name], limit=1))
        except Exception as e:  # noqa: BLE001 - report every kind of failure
            problems.append(f"metric '{m.name}' does not run: {e}")

    actual: dict[str, set[str]] = {}
    for ent in catalog.entities.values():
        base = next((m for m in catalog.metrics.values() if m.kind == "simple" and m.entity == ent.name), None)
        if base is None:
            problems.append(f"entity '{ent.name}' has no metrics")
            continue
        for d in ent.dimensions:
            try:
                res = run(MetricQuery(metrics=[base.name], dimensions=[d], limit=500))
            except Exception as e:  # noqa: BLE001
                problems.append(f"dimension '{d}' of entity '{ent.name}' does not run: {e}")
                continue
            vals = {str(r[0]) for r in res.rows if r[0] is not None}
            declared = set(catalog.dimensions[d].values)
            if declared:
                extra = vals - declared
                if extra:
                    problems.append(f"dimension '{d}' ({ent.name}): values in the data but not in the catalog: {sorted(extra)}")
                actual.setdefault(d, set()).update(vals)

    for d, vals in actual.items():
        absent = set(catalog.dimensions[d].values) - vals
        if absent:
            problems.append(f"dimension '{d}': declared values never seen in the data: {sorted(absent)}")
    return problems
