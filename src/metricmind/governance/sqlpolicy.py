"""SQL policy engine: the gatekeeper for every statement that reaches the warehouse.

Principle: parse -> validate the AST -> rewrite the AST (row-level security, row cap) -> serialise.
What gets executed is the serialised AST, never the text that was submitted, so comments,
stacked statements and other tricks that depend on how a string is read cannot get through.

Checks (all violations are collected, not just the first):
  statement  : exactly one statement, a SELECT (CTEs and set operations are fine)
  nodes      : no DDL/DML/PRAGMA/SET/COPY/ATTACH/DESCRIBE/INTO/PIVOT/UNNEST/COLUMNS(...)
  tables     : unqualified, governed, allowed for the role; CTEs may not shadow real tables;
               no table functions, no file paths
  functions  : allowlist
  PII        : blocked identifiers, SELECT * over personal-data tables, whole-row references
  cost       : join count and conditions, nesting depth, node count, no recursion  (not for
               trusted, compiler-generated SQL)
Rewrites: row-level security predicates per table; a LIMIT no larger than the role's row cap."""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from ..catalog import Catalog
from .policy import Policies, parse_predicate


def _types(*names: str) -> tuple[type, ...]:
    out: list[type] = []
    for n in names:
        t = getattr(exp, n, None)
        if isinstance(t, type):
            out.append(t)
    return tuple(out)


SET_OPS = _types("Union", "Except", "Intersect", "SetOperation")
FORBIDDEN_NODES = _types(
    "Insert", "Update", "Delete", "Create", "Drop", "Alter", "AlterTable", "Command", "Copy", "Merge",
    "Set", "Use", "Pragma", "Attach", "Detach", "Transaction", "Commit", "Rollback", "Describe", "Show",
    "Analyze", "Into", "Pivot", "Unnest", "Columns", "TruncateTable", "Grant",
)
DENIED_TYPED = {"ReadCSV"}
RESERVED_NAMES = {"meta"}

ALLOWED_ANON = frozenset("""
    median mode quantile quantile_cont quantile_disc approx_quantile corr covar_pop covar_samp regr_slope
    regr_intercept regr_r2 kurtosis skewness entropy isnan isinf ifnull nvl greatest least dayname monthname
    weekofyear week last_day date_add date_sub datediff date_diff date_part time_bucket strftime year month day
    quarter hour minute dayofweek dayofyear yearweek abs sign sqrt pow power ln log log10 log2 exp ceil
    ceiling floor round trunc cbrt degrees radians mod fdiv fmod lower upper trim ltrim rtrim length len left
    right substr substring replace concat concat_ws contains starts_with ends_with strlen bool_and bool_or
    arg_min arg_max any_value first last count_if sum_if string_agg list_agg bit_and bit_or
""".split())


def _is_query(node: exp.Expression) -> bool:
    if isinstance(node, exp.Subquery):
        return _is_query(node.unnest())
    return isinstance(node, (exp.Select, *SET_OPS))


def _select_depth(node: exp.Expression) -> int:
    n, parent = 0, node.parent
    while parent is not None:
        if isinstance(parent, exp.Select):
            n += 1
        parent = parent.parent
    return n

def _links_two_sides(cond: exp.Expression) -> bool:
    """True when an ON condition contains an equality between columns of two different tables
    (t1.a = t2.b). Constant conditions (ON TRUE, ON 1 = 1) and one-sided conditions are cross joins in disguise."""
    for eq in cond.find_all(exp.EQ):
        left = {c.table.lower() for c in eq.this.find_all(exp.Column) if c.table}
        right = {c.table.lower() for c in eq.expression.find_all(exp.Column) if c.table}
        if left and right and left.isdisjoint(right):
            return True
    return False

@dataclass
class Violation:
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.message}"


@dataclass
class PolicyDecision:
    allowed: bool
    sql: str = ""                                   # the SQL to execute (empty when denied)
    violations: list[Violation] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    rls_tables: list[str] = field(default_factory=list)
    row_limit: int = 0

    def reasons(self) -> list[str]:
        return [str(v) for v in self.violations]


class SqlPolicyEngine:
    def __init__(self, catalog: Catalog, policies: Policies) -> None:
        self.catalog = catalog
        self.policies = policies
        self.governed = {t.lower() for t in catalog.tables}
        self.reserved = self.governed | RESERVED_NAMES
        self.pii_by_table = {t.name.lower(): {c.lower() for c in t.pii_columns}
                             for t in catalog.tables.values() if t.pii_columns}
        self.pii_names: set[str] = set().union(*self.pii_by_table.values()) if self.pii_by_table else set()

    # ------------------------------------------------------------------------------------
    @staticmethod
    def _deny(*violations: Violation) -> PolicyDecision:
        return PolicyDecision(allowed=False, violations=list(violations))

    def check(self, sql: str, role_name: str, *, trusted: bool = False) -> PolicyDecision:
        """Decide whether `role_name` may run `sql`. `trusted` marks SQL produced by our own metric
        compiler: it is still checked for security, only the ad-hoc cost limits are skipped."""
        role = self.policies.role(role_name)
        d = self.policies.defaults

        if not trusted and not role.allow_sql:
            return self._deny(Violation("sql_not_allowed",
                                        f"role '{role_name}' may use governed metrics but not free-form SQL"))
        if not trusted and len(sql) > d.max_sql_chars:
            return self._deny(Violation("complexity", f"the SQL is longer than {d.max_sql_chars} characters"))

        try:
            statements = [s for s in sqlglot.parse(sql, read="duckdb") if s is not None]
        except SqlglotError as e:
            return self._deny(Violation("parse_error", f"cannot parse the SQL: {str(e)[:200]}"))
        if len(statements) != 1:
            return self._deny(Violation("multi_statement", "exactly one statement is allowed"))
        tree = statements[0]
        if not _is_query(tree):
            return self._deny(Violation("not_select", f"only SELECT queries are allowed, got {type(tree).__name__}"))

      
        # comments are not part of the statement: drop them so they are never executed, logged or audited
        for node in [tree, *tree.find_all(exp.Expression)]:
            node.comments = None

        seen: set[tuple[str, str]] = set()
        violations: list[Violation] = []

        def deny(code: str, message: str) -> None:
            if (code, message) not in seen:
                seen.add((code, message))
                violations.append(Violation(code, message))

        # ---- forbidden node types anywhere in the tree ----
        if FORBIDDEN_NODES:
            for node in tree.find_all(*FORBIDDEN_NODES):
                deny("unsafe_node", f"{type(node).__name__} is not allowed")

        # ---- CTEs ----
        ctes = {c.alias.lower() for c in tree.find_all(exp.CTE) if c.alias}
        for name in sorted(ctes & self.reserved):
            deny("cte_shadow", f"a CTE may not be named '{name}': it would shadow a real table")
        for w in tree.find_all(exp.With):
            if w.args.get("recursive"):
                deny("complexity", "recursive queries are not allowed")

        # ---- tables ----
        tables: list[str] = []
        table_nodes: list[exp.Table] = []
        for t in tree.find_all(exp.Table):
            if not isinstance(t.this, exp.Identifier):
                deny("table_function", "table functions and file paths are not allowed in FROM")
                continue
            name = t.name.lower()
            qualified = bool(t.args.get("db") or t.args.get("catalog"))
            if not qualified and name in ctes:
                continue                                         # a reference to a CTE
            if qualified:
                deny("table_unqualified", f"schema-qualified table '{t.sql(dialect='duckdb')}' is not allowed")
                continue
            if name not in self.governed:
                deny("table_denied", f"'{name}' is not a governed table")
                continue
            if not role.allows_table(name):
                deny("table_denied", f"role '{role_name}' has no access to table '{name}'")
                continue
            table_nodes.append(t)
            if name not in tables:
                tables.append(name)

        # ---- functions ----
        for f in tree.find_all(exp.Func):
            if isinstance(f, exp.Anonymous):
                fname = f.name.lower()
                if fname not in ALLOWED_ANON:
                    deny("function_denied", f"function '{fname}' is not allowed")
            elif type(f).__name__ in DENIED_TYPED:
                deny("function_denied", f"function {type(f).__name__} is not allowed")

        # ---- personal data ----
        if not role.pii and self.pii_names:
            for ident in tree.find_all(exp.Identifier):
                if ident.name.lower() in self.pii_names:
                    deny("pii_column", f"column '{ident.name}' contains personal data")
            pii_tables_used = [t for t in tables if t in self.pii_by_table]
            if pii_tables_used:
                for star in tree.find_all(exp.Star):
                    if not isinstance(star.parent, exp.Count):
                        deny("star_pii", "SELECT * is not allowed on tables with personal data; name the columns")
                        break
                aliases = {n.alias_or_name.lower() for n in table_nodes if n.name.lower() in self.pii_by_table}
                for col in tree.find_all(exp.Column):
                    if not col.table and col.name.lower() in aliases:
                        deny("row_ref", f"'{col.name}' refers to a whole row, which would include personal data")

        # ---- cost (ad-hoc SQL only) ----
        if not trusted:
            joins = list(tree.find_all(exp.Join))
            if len(joins) > d.max_joins:
                deny("complexity", f"more than {d.max_joins} joins")
            for j in joins:
                on = j.args.get("on")
                if j.args.get("method"):
                    deny("join_condition", "NATURAL joins are not allowed")
                elif j.args.get("using"):
                    continue
                elif on is None:
                    deny("join_condition", "every join needs an ON or USING condition (no cross or comma joins)")
                elif not _links_two_sides(on):
                    deny("join_condition", "a join condition must contain an equality between columns of the two "
                                           "sides (a.x = b.y); constant or one-sided conditions are cross joins in disguise")
            depth = max((_select_depth(s) for s in tree.find_all(exp.Select)), default=0)
            if depth > d.max_subquery_depth:
                deny("complexity", f"subqueries are nested more than {d.max_subquery_depth} levels deep")
            if sum(1 for _ in tree.find_all(exp.Expression)) > d.max_nodes:
                deny("complexity", "the query is too large")

        if violations:
            return PolicyDecision(allowed=False, violations=violations, tables=tables)

        # ---- rewrite: row-level security ----
        rls = {k.lower(): p for k, p in role.row_filters.items()}
        rls_tables: list[str] = []
        for t in table_nodes:                               # collected first: we mutate the tree below
            name = t.name.lower()
            if name not in rls:
                continue
            inner = exp.select("*").from_(name).where(parse_predicate(rls[name]).copy())
            sub = inner.subquery()
            alias = t.args.get("alias")
            sub.set("alias", alias.copy() if alias is not None
                    else exp.TableAlias(this=exp.to_identifier(t.name)))
            t.replace(sub)
            if name not in rls_tables:
                rls_tables.append(name)

        # ---- rewrite: row cap ----
        cap = self.policies.max_rows(role_name)
        if isinstance(tree, exp.Select):
            lim = tree.args.get("limit")
            ok = False
            if lim is not None:
                val = lim.args.get("expression")
                ok = isinstance(val, exp.Literal) and val.is_int and int(val.name) <= cap + 1
            if not ok:
                tree = tree.limit(cap + 1)   # one row beyond the cap, so a cut-off result can be reported as truncated

        return PolicyDecision(allowed=True, sql=tree.sql(dialect="duckdb"), tables=tables,
                              rls_tables=rls_tables, row_limit=cap)
