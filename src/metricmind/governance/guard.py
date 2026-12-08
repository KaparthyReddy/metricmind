"""The Guard: the single entry point to data. Agents, the API and the CLI never talk to the warehouse
directly; they ask the Guard, which authorises, compiles, validates, rewrites, executes and audits."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from ..catalog import Catalog, MetricQuery, compile_query, load_catalog
from ..config import Settings, get_settings
from ..errors import AccessDenied, CatalogError, MetricMindError, PolicyViolation
from ..warehouse import QueryResult, Warehouse
from .audit import AuditLog
from .policy import Policies, Principal, RolePolicy, load_policies
from .sqlpolicy import PolicyDecision, SqlPolicyEngine


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


@dataclass
class GovernedResult:
    kind: str                                   # "metrics" | "sql"
    request_id: str
    result: QueryResult
    sql: str                                    # what actually ran, after the policy rewrite
    params: list[Any]
    tables: list[str]
    rls_tables: list[str]
    elapsed_ms: float
    as_of: str
    metrics: list[str] = field(default_factory=list)
    dimensions: list[str] = field(default_factory=list)
    grain: str | None = None
    time_range: tuple[date, date] | None = None
    uncertified: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind, "request_id": self.request_id, "columns": self.result.columns,
            "rows": self.result.records(json_safe=True), "truncated": self.result.truncated,
            "sql": self.sql, "tables": self.tables, "row_filters_applied": self.rls_tables,
            "elapsed_ms": round(self.elapsed_ms, 2), "as_of": self.as_of, "metrics": self.metrics,
            "dimensions": self.dimensions, "grain": self.grain,
            "time_range": [d.isoformat() for d in self.time_range] if self.time_range else None,
            "uncertified": self.uncertified, "notes": self.notes,
        }


class Guard:
    def __init__(self, *, catalog: Catalog, warehouse: Warehouse, policies: Policies, audit: AuditLog,
                 engine: SqlPolicyEngine | None = None) -> None:
        self.catalog = catalog
        self.wh = warehouse
        self.policies = policies
        self.audit = audit
        self.engine = engine or SqlPolicyEngine(catalog, policies)

    # ------------------------------------------------------------------ authorisation
    def _authorize_metrics(self, role_name: str, role: RolePolicy, names: list[str]) -> None:
        if "*" not in role.metrics:
            allowed = {self.catalog.metric(m).name for m in role.metrics}
            denied = [n for n in names if n not in allowed]
            if denied:
                raise AccessDenied(f"role '{role_name}' may not query: {', '.join(denied)}", suggestions=sorted(allowed))
        if role.certified_only:
            drafts = [n for n in names if not self.catalog.metrics[n].certified]
            if drafts:
                raise AccessDenied(f"role '{role_name}' may only use certified metrics; not certified: {', '.join(drafts)}")

    def _authorize_dimensions(self, role_name: str, role: RolePolicy, names: list[str]) -> None:
        if "*" in role.dimensions:
            return
        allowed = {self.catalog.dimension(d).name for d in role.dimensions}
        denied = [n for n in names if n not in allowed]
        if denied:
            raise AccessDenied(f"role '{role_name}' may not slice by: {', '.join(denied)}", suggestions=sorted(allowed))

    @staticmethod
    def _violation(decision: PolicyDecision) -> PolicyViolation:
        reasons = decision.reasons()
        return PolicyViolation("the query was rejected by the access policy: " + "; ".join(reasons),
                               detail={"violations": reasons})

    # ------------------------------------------------------------------ governed operations
    def metric_query(self, principal: Principal, query: MetricQuery, *, request_id: str | None = None,
                     question: str | None = None) -> GovernedResult:
        rid = request_id or new_request_id()
        t0 = time.perf_counter()
        rec: dict[str, Any] = dict(request_id=rid, user=principal.user, role=principal.role,
                                   action="metric_query", question=question, query=query.model_dump(mode="json"))
        try:
            role = self.policies.role(principal.role)
            names = [self.catalog.metric(m).name for m in query.metrics]
            self._authorize_metrics(principal.role, role, names)
            dims = [self.catalog.dimension(d).name for d in [*query.dimensions, *[f.dimension for f in query.filters]]]
            self._authorize_dimensions(principal.role, role, dims)

            cap = self.policies.max_rows(principal.role)
            as_of = self.wh.as_of()
            cq = compile_query(self.catalog, query, as_of=as_of, max_rows=cap + 1)
            decision = self.engine.check(cq.sql, principal.role, trusted=True)
            if not decision.allowed:
                raise self._violation(decision)
            res = self.wh.execute(decision.sql, cq.params, max_rows=cap)
        except Exception as e:  # noqa: BLE001 - audit every failure, then re-raise unchanged
            self.audit.record(**rec, allowed=False, error=getattr(e, "code", type(e).__name__),
                              message=str(e)[:500], elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))
            raise

        elapsed = (time.perf_counter() - t0) * 1000
        self.audit.record(**rec, allowed=True, sql=decision.sql[:6000], tables=decision.tables,
                          row_filters=decision.rls_tables, rows=len(res.rows), truncated=res.truncated,
                          elapsed_ms=round(elapsed, 2))
        return GovernedResult(
            kind="metrics", request_id=rid, result=res, sql=decision.sql, params=cq.params,
            tables=decision.tables, rls_tables=decision.rls_tables, elapsed_ms=elapsed, as_of=as_of.isoformat(),
            metrics=cq.metrics, dimensions=cq.dimensions, grain=cq.grain, time_range=cq.time_range,
            uncertified=[m for m in cq.metrics if not self.catalog.metrics[m].certified], notes=cq.notes)

    def sql(self, principal: Principal, sql: str, *, request_id: str | None = None,
            question: str | None = None) -> GovernedResult:
        rid = request_id or new_request_id()
        t0 = time.perf_counter()
        rec: dict[str, Any] = dict(request_id=rid, user=principal.user, role=principal.role,
                                   action="sql", question=question, query=sql[:6000])
        try:
            decision = self.engine.check(sql, principal.role)
            if not decision.allowed:
                raise self._violation(decision)
            res = self.wh.execute(decision.sql, [], max_rows=decision.row_limit)
        except Exception as e:  # noqa: BLE001
            self.audit.record(**rec, allowed=False, error=getattr(e, "code", type(e).__name__),
                              message=str(e)[:500], elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))
            raise

        elapsed = (time.perf_counter() - t0) * 1000
        self.audit.record(**rec, allowed=True, sql=decision.sql[:6000], tables=decision.tables,
                          row_filters=decision.rls_tables, rows=len(res.rows), truncated=res.truncated,
                          elapsed_ms=round(elapsed, 2))
        return GovernedResult(kind="sql", request_id=rid, result=res, sql=decision.sql, params=[],
                              tables=decision.tables, rls_tables=decision.rls_tables, elapsed_ms=elapsed,
                              as_of=self.wh.as_of().isoformat())

    def explain_sql(self, principal: Principal, sql: str, *, trusted: bool = False) -> PolicyDecision:
        """What would happen to this SQL? (nothing is executed, nothing is audited)"""
        return self.engine.check(sql, principal.role, trusted=trusted)


def build_guard(settings: Settings | None = None, *, warehouse: Warehouse | None = None,
                audit_path: str | Path | None = None) -> Guard:
    s = settings or get_settings()
    catalog = load_catalog(s.catalog_path)
    policies = load_policies(s.policies_path)
    problems = policies.validate(catalog)
    if problems:
        raise CatalogError("the policies are invalid:\n - " + "\n - ".join(problems), detail={"problems": problems})
    wh = warehouse or Warehouse(s.warehouse_path, max_rows=s.max_rows, timeout_s=s.query_timeout_s)
    audit = AuditLog(audit_path or (s.var_dir / "audit" / "audit.jsonl"))
    return Guard(catalog=catalog, warehouse=wh, policies=policies, audit=audit)
