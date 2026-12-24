"""Turns observations into the answer text: deterministic, cited, caveated.

Every sentence that states a figure cites its evidence ([q1], [c2], [d1] ...), every figure is formatted
from the evidence by code, and numbers the composer derives itself (shares, totals, row counts) are
returned in `Composed.derived` so the verifier knows where they came from."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from ..catalog import Catalog
from .formatting import fmt, fmt_change_abs, fmt_pct_change, fmt_signed
from .models import Observation, Plan
from .nlu import Parsed

MAX_ROWS = 12
REFUSAL_CODES = frozenset({"access_denied", "policy_violation"})
CONCENTRATED_SHARE = 0.5          # the top group carries at least this share of the movement ...
CONCENTRATED_SPREAD = 0.25        # ... and its relative change differs from the other groups by this much
_BULLET = re.compile(r"(?m)^\s*[-*]\s+")
_HEADING_ONLY = re.compile(r"^\*\*[^*]+\*\*$")


def label(name: str) -> str:
    return name.replace("_", " ")


def _esc(v: Any) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def _range(rng: Any) -> str:
    if not rng:
        return "all available data"
    a, b = rng
    return str(a) if a == b else f"{a} to {b}"


def _quote(text: str, limit: int = 320) -> str:
    t = " ".join(_BULLET.sub("", text).split())
    if len(t) <= limit:
        return t
    cut = t[:limit]
    end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
    if end > limit * 0.5:
        return cut[: end + 1]
    return cut[: cut.rfind(" ")] + "…"


@dataclass
class Composed:
    text: str
    summary: str
    status: str
    derived: list[float] = field(default_factory=list)
    trusted_text: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    follow_ups: list[str] = field(default_factory=list)


class _State:
    def __init__(self) -> None:
        self.derived: list[float] = []
        self.trusted: list[str] = []
        self.sources: list[dict[str, Any]] = []
        self.caveats: list[str] = []
        self.no_data = False


class Composer:
    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    # ------------------------------------------------------------------ entry point
    def compose(self, *, question: str, parsed: Parsed | None, plan: Plan, observations: list[Observation],
                role: str, as_of: date, extra_assumptions: list[str] | None = None) -> Composed:
        st = _State()
        assumptions = list(dict.fromkeys([*plan.assumptions, *(extra_assumptions or [])]))
        st.trusted.extend(assumptions)

        if plan.intent in ("clarify", "refuse"):
            lines = [plan.message or "I need a bit more information."]
            if plan.suggestions:
                lines += ["", "You could ask, for example:", *[f"- {s}" for s in plan.suggestions]]
            st.trusted += [plan.message, *plan.suggestions]
            return Composed(text="\n".join(lines), summary=plan.message,
                            status="clarify" if plan.intent == "clarify" else "refused", trusted_text=st.trusted,
                            assumptions=assumptions, follow_ups=list(plan.suggestions))

        ok = [o for o in observations if o.ok]
        bad = [o for o in observations if not o.ok]
        status = "ok"
        body: list[str]
        if not observations:
            status, body = "error", ["I could not build a plan to answer that."]
        elif not ok:
            status = "refused" if all((o.error or {}).get("code") in REFUSAL_CODES for o in bad) else "error"
            body = ["I couldn't answer that."] + self._errors(st, bad, role)
        else:
            body = self._body(st, plan.intent, parsed, ok)
            adjusted = [a for a in assumptions if a.startswith("adjusted:")]
            if adjusted:
                body = [f"_Note: I changed your question slightly: {'; '.join(a[len('adjusted: '):] for a in adjusted)}._",
                        "", *body]
            if st.no_data:
                status = "no_data"
            if bad:
                status = "partial"
                body += ["", "**Part of the analysis could not be completed:**", "", *self._errors(st, bad, role)]

        notes = self._notes(st, ok, role)
        lines = [*body]
        if assumptions:
            lines += ["", "**Assumptions**", "", *[f"- {a}" for a in assumptions]]
        if notes:
            lines += ["", "**Notes**", "", *[f"- {n}" for n in notes]]
        ids = " ".join(f"[{o.id}]" for o in observations if o.id)
        lines += ["", f"_Data as of {as_of.isoformat()}" + (f" · evidence: {ids}" if ids else "") + "_"]

        first = next((ln for ln in body if ln.strip() and not ln.startswith(("|", "-", "#", ">"))
                      and not _HEADING_ONLY.match(ln.strip())), "")
        return Composed(text="\n".join(lines), summary=first.replace("**", ""), status=status, derived=st.derived,
                        trusted_text=st.trusted, assumptions=assumptions, caveats=[*st.caveats, *notes],
                        sources=st.sources, follow_ups=self._follow_ups(parsed))

    def evidence_only(self, observations: list[Observation]) -> list[str]:
        """Just the evidence tables, with no narrative: what is shown when the narrative cannot be verified."""
        st = _State()
        lines: list[str] = []
        for o in observations:
            if not o.ok:
                continue
            if o.kind in ("table", "forecast"):
                lines += [f"**{o.summary}** [{o.id}]", "", *self._table(st, o), ""]
            elif o.kind == "compare":
                lines += [f"**{o.summary}** [{o.id}]", "", *self._compare_table(o), ""]
        return lines

    # ------------------------------------------------------------------ dispatch
    def _body(self, st: _State, intent: str, parsed: Parsed | None, ok: list[Observation]) -> list[str]:
        def first(kind: str) -> Observation | None:
            return next((o for o in ok if o.kind == kind), None)

        if intent in ("metric", "rank", "sql"):
            o = first("table")
            return (self._with_filters(st, self._metric_lines(st, o, parsed), o) if o
                    else ["There is no table to show."])
        if intent == "compare":
            o = first("compare")
            return (self._with_filters(st, self._compare_lines(st, o), o) if o
                    else ["There is no comparison to show."])
            return self._compare_lines(st, o) if o else ["There is no comparison to show."]
        if intent == "explain":
            return self._explain_lines(st, ok)
        if intent in ("describe", "catalog"):
            o = first("definition")
            if o is None:
                return ["There is no definition to show."]
            return self._describe_lines(st, o) if o.tool == "describe_metric" else self._catalog_lines(st, o)
        if intent == "docs":
            o = first("docs")
            return self._docs_lines(st, o) if o else ["There are no documents to show."]
        if intent == "forecast":
            o = first("forecast")
            return self._forecast_lines(st, o) if o else ["There is no forecast to show."]
        return [o.summary for o in ok]

    @staticmethod
    def _with_filters(st: _State, lines: list[str], obs: Observation) -> list[str]:
        """State which slice of the data the numbers cover, right under the headline sentence."""
        fs = obs.data.get("filters") or []
        if not fs or not lines:
            return lines
        st.trusted.extend(fs)
        return [lines[0], "", f"_Filters applied: {'; '.join(fs)}_", "", *lines[1:]]

    # ------------------------------------------------------------------ tables
    @staticmethod
    def _cell(unit: str, v: Any) -> str:
        if unit == "text" and isinstance(v, float):
            return f"{v:,.2f}"
        return _esc(fmt(v, unit))

    def _table(self, st: _State, obs: Observation, *, latest: bool = False, max_rows: int = MAX_ROWS) -> list[str]:
        d = obs.data
        cols, units, rows = d["columns"], d["units"], d["rows"]
        shown = rows[-max_rows:] if latest else rows[:max_rows]
        out = ["| " + " | ".join(label(c) for c in cols) + " |",
               "|" + "|".join("---" if units[c] in ("text", "date") else "---:" for c in cols) + "|"]
        for r in shown:
            out.append("| " + " | ".join(self._cell(units[c], v) for c, v in zip(cols, r)) + " |")
        if len(rows) > len(shown):
            st.derived.append(float(len(shown)))
            out += ["", f"_Showing the {'latest' if latest else 'first'} {len(shown)} of {len(rows)} rows._"]
        return out

    # ------------------------------------------------------------------ metric / rank / sql
    def _metric_lines(self, st: _State, obs: Observation, parsed: Parsed | None) -> list[str]:
        d = obs.data
        cols, units, rows = d["columns"], d["units"], d["rows"]
        metrics, dims, grain = d["metrics"], d["dimensions"], d["grain"]
        when = _range(d["time_range"])
        names = ", ".join(f"**{label(m)}**" for m in metrics) or "the result"
        if not rows:
            st.no_data = True
            return [f"No rows came back for {names} ({when}). [{obs.id}]"]

        if obs.tool == "sql":
            return [f"Your query returned {len(rows)} row(s). [{obs.id}]", "", *self._table(st, obs)]

        if not dims and not grain:
            lines = [f"For {when}:", ""]
            lines += [f"- **{label(m)}**: **{fmt(rows[0][cols.index(m)], units[m])}** [{obs.id}]" for m in metrics]
            return lines

        if grain and not dims:
            m0 = metrics[0]
            i = cols.index(m0)
            vals = [(r[i], r[0]) for r in rows if r[i] is not None]
            lines = [f"{label(m0).capitalize()} by {grain} for {when} ({len(rows)} points): [{obs.id}]"]
            if vals:
                hi, lo, last = max(vals, key=lambda x: x[0]), min(vals, key=lambda x: x[0]), vals[-1]
                lines.append(f"Highest **{fmt(hi[0], units[m0])}** ({hi[1]}), lowest **{fmt(lo[0], units[m0])}** "
                             f"({lo[1]}), latest **{fmt(last[0], units[m0])}** ({last[1]}).")
            return lines + ["", *self._table(st, obs, latest=True)]

        by = ", ".join([*dims, *([grain] if grain else [])])
        lines: list[str] = []
        if parsed is not None and parsed.intent == "rank" and dims:
            m0, i = metrics[0], cols.index(metrics[0])
            top = " / ".join(str(x) for x in rows[0][: len(dims)])
            word = "highest" if parsed.descending else "lowest"
            lines.append(f"**{top}** has the {word} {label(m0)}: **{fmt(rows[0][i], units[m0])}** (for {when}). [{obs.id}]")
            lines.append("")
        else:
            lines.append(f"{names} by {by} for {when}: [{obs.id}]")
            lines.append("")
        return lines + self._table(st, obs, latest=bool(grain))

    # ------------------------------------------------------------------ compare
    def _compare_sentence(self, m: str, cur: Any, base: Any, delta: Any, pct: Any, cur_r: str, base_r: str,
                          base_label: str, eid: str) -> str:
        u = self.catalog.metrics[m].unit
        head = (f"**{label(m)}** was **{fmt(cur, u)}** in {cur_r}, against **{fmt(base, u)}** in {base_r} "
                f"({base_label})")
        if delta is None:
            return head + f"; the change cannot be computed. [{eid}]"
        if delta == 0:
            return head + f": unchanged. [{eid}]"
        verb = "up" if delta > 0 else "down"
        if pct is None:
            rel = " (no percentage: the baseline was zero)"
        else:
            rel = f" ({fmt_pct_change(pct)}{' relative' if u == 'ratio' else ''})"
        return head + f": {verb} **{fmt_change_abs(delta, u)}**{rel}. [{eid}]"

    def _compare_table(self, obs: Observation, max_rows: int = MAX_ROWS) -> list[str]:
        d = obs.data
        cols, roles, units, rows = d["columns"], d["roles"], d["units"], d["rows"][:max_rows]
        single = len(d["metrics"]) == 1
        names = {"current": "current", "baseline": "baseline", "delta": "change", "pct": "% change"}

        def head(c: str) -> str:
            role = roles[c]
            if role == "dim":
                return label(c)
            return names[role] if single else f"{label(c.split('__')[0])} {names[role]}"

        def cell(c: str, v: Any) -> str:
            role, u = roles[c], units[c]
            if role == "dim":
                return _esc(v)
            if role in ("current", "baseline"):
                return fmt(v, u)
            return fmt_signed(v, u) if role == "delta" else fmt_pct_change(v)

        out = ["| " + " | ".join(head(c) for c in cols) + " |",
               "|" + "|".join("---" if roles[c] == "dim" else "---:" for c in cols) + "|"]
        out += ["| " + " | ".join(cell(c, v) for c, v in zip(cols, r)) + " |" for r in rows]
        return out

    def _compare_lines(self, st: _State, obs: Observation) -> list[str]:
        d = obs.data
        cols, rows, dims, metrics = d["columns"], d["rows"], d["dimensions"], d["metrics"]
        cur_r, base_r = _range(d["current_range"]), _range(d["baseline_range"])
        if not rows:
            st.no_data = True
            return [f"There is no data for {cur_r} or {base_r}. [{obs.id}]"]

        def pick(row: list[Any], m: str, suffix: str) -> Any:
            return row[cols.index(f"{m}__{suffix}")]

        if not dims:
            return [self._compare_sentence(m, pick(rows[0], m, "current"), pick(rows[0], m, "baseline"),
                                           pick(rows[0], m, "delta"), pick(rows[0], m, "pct"), cur_r, base_r,
                                           d["baseline_label"], obs.id) for m in metrics]
        m = metrics[0]
        top = rows[0]
        who = " / ".join(str(x) for x in top[: len(dims)])
        lines = [f"Comparing {cur_r} with {base_r} ({d['baseline_label']}), the biggest change in "
                 f"**{label(m)}** is in **{who}**:", "",
                 self._compare_sentence(m, pick(top, m, "current"), pick(top, m, "baseline"), pick(top, m, "delta"),
                                        pick(top, m, "pct"), cur_r, base_r, d["baseline_label"], obs.id), ""]
        lines += self._compare_table(obs)
        if len(rows) > MAX_ROWS:
            st.derived.append(float(MAX_ROWS))
            lines += ["", f"_Showing the first {MAX_ROWS} of {len(rows)} groups._"]
        return lines

    # ------------------------------------------------------------------ explain
    def _explain_lines(self, st: _State, ok: list[Observation]) -> list[str]:
        comps = [o for o in ok if o.kind == "compare"]
        docs = [o for o in ok if o.kind == "docs"]
        overall = next((o for o in comps if not o.data["dimensions"]), None)
        by_dim = [o for o in comps if o.data["dimensions"]]
        lines: list[str] = []
        if overall:
            lines += ["**What changed**", "", *self._with_filters(st, self._compare_lines(st, overall), overall)]
        ref = overall or (by_dim[0] if by_dim else None)
        if by_dim and ref is not None:
            lines += ["", *self._driver_lines(st, by_dim, overall, ref.data["metrics"][0])]
        lines += ["", *self._explain_docs(st, docs)]
        lines += ["", "_A change in the data shows where something happened; documents are the only evidence "
                      "of why._"]
        return lines

    def _driver_lines(self, st: _State, by_dim: list[Observation], overall: Observation | None,
                      metric: str) -> list[str]:
        """Where did the movement come from? For additive metrics a driver is a group that (1) carries at least
        half of the total movement, (2) accounts for at least half of the overall change and (3) moved clearly
        differently, in relative terms, from the other groups. If every group moved the same way by a similar
        amount, the change is broad-based, which points at something that hit the whole slice."""
        unit = self.catalog.metrics[metric].unit
        additive = unit in ("currency", "count", "units")
        head = ["**Where it came from**", ""]

        ov_delta = ov_pct = None
        if overall is not None and overall.data["rows"]:
            cols, row = overall.data["columns"], overall.data["rows"][0]
            ov_delta, ov_pct = row[cols.index(f"{metric}__delta")], row[cols.index(f"{metric}__pct")]

        stats: list[dict[str, Any]] = []
        for o in by_dim:
            d = o.data
            rows = d["rows"]
            if not rows:
                continue
            di, pi = d["columns"].index(f"{metric}__delta"), d["columns"].index(f"{metric}__pct")
            deltas = [r[di] or 0.0 for r in rows]
            total = sum(abs(x) for x in deltas)
            if total == 0:
                continue
            pcts = [r[pi] for r in rows if r[pi] is not None]
            moving = [x for x in deltas if x != 0]
            up, down = all(x > 0 for x in moving), all(x < 0 for x in moving)
            agrees = ov_delta in (None, 0) or (ov_delta > 0) == up
            stats.append({"obs": o, "dim": d["dimensions"][0], "rows": rows, "di": di, "pi": pi, "n": len(rows),
                          "share": abs(deltas[0]) / total, "pcts": pcts,
                          "spread": (max(pcts) - min(pcts)) if len(pcts) >= 2 else 0.0,
                          "uniform": (up or down) and agrees})
        if not stats:
            return [*head, "The breakdowns show no movement in any group."]

        def top_move(s: dict[str, Any]) -> float:
            return abs(s["rows"][0][s["di"]] or 0.0)

        if not additive:                                   # ratios do not add up: report the biggest mover
            s = max(stats, key=top_move)
            top = s["rows"][0]
            rel = f", {fmt_pct_change(top[s['pi']])} relative" if top[s["pi"]] is not None else ""
            lines = [*head, f"The biggest mover is **{label(s['dim'])} = {top[0]}**: "
                            f"**{fmt_signed(top[s['di']], unit)}**{rel}. [{s['obs'].id}]"]
            return lines + ["", *self._compare_table(s["obs"], max_rows=6)]

        concentrated = [s for s in stats if s["n"] >= 2 and s["share"] >= CONCENTRATED_SHARE
                        and s["spread"] >= CONCENTRATED_SPREAD
                        and (ov_delta in (None, 0) or top_move(s) >= 0.5 * abs(ov_delta))]
        if concentrated:
            s = max(concentrated, key=lambda x: x["spread"])
            top = s["rows"][0]
            st.derived.append(s["share"])
            pct = top[s["pi"]]
            against = f", against {fmt_pct_change(ov_pct)} overall" if ov_pct is not None else ""
            pct_txt = f" ({fmt_pct_change(pct)}{against})" if pct is not None else ""
            lines = [*head, f"The change is concentrated in **{label(s['dim'])}**: **{top[0]}** moved by "
                            f"**{fmt_signed(top[s['di']], unit)}**{pct_txt}, {fmt(s['share'], 'ratio')} of the total "
                            f"movement across {label(s['dim'])} groups. [{s['obs'].id}]"]
            return lines + ["", *self._compare_table(s["obs"], max_rows=6)]

        uniform = [s for s in stats if s["n"] >= 2 and len(s["pcts"]) >= 2 and s["uniform"]]
        if uniform:
            s = max(uniform, key=lambda x: x["n"])
            lo, hi = min(s["pcts"]), max(s["pcts"])
            overall_txt = f" ({fmt_pct_change(ov_pct)} overall)" if ov_pct is not None else ""
            lines = [*head,
                     f"No single segment explains the change. It is **broad-based across {label(s['dim'])}**: every "
                     f"group moved the same way, between {fmt_pct_change(lo)} and {fmt_pct_change(hi)}{overall_txt}. "
                     f"[{s['obs'].id}]", "",
                     "That pattern points to something that affected the whole slice (an incident, a price or "
                     "policy change) rather than one segment."]
            return lines + ["", *self._compare_table(s["obs"], max_rows=6)]

        s = max(stats, key=top_move)
        top = s["rows"][0]
        rel = f", {fmt_pct_change(top[s['pi']])}" if top[s["pi"]] is not None else ""
        lines = [*head, f"No single segment explains the change: the groups moved in different directions. The "
                        f"largest mover by **{label(s['dim'])}** is **{top[0]}** "
                        f"({fmt_signed(top[s['di']], unit)}{rel}). [{s['obs'].id}]"]
        return lines + ["", *self._compare_table(s["obs"], max_rows=6)]

    def _relevant_hits(self, docs: list[Observation]) -> list[tuple[dict[str, Any], str]]:
        pairs = [(h, o.id) for o in docs for h in o.data["hits"] if h["relevant"]]
        out: list[tuple[dict[str, Any], str]] = []
        seen: set[str] = set()
        for h, oid in sorted(pairs, key=lambda p: -p[0]["score"]):
            if h["doc_id"] not in seen:
                seen.add(h["doc_id"])
                out.append((h, oid))
        return out

    def _register_source(self, st: _State, h: dict[str, Any], oid: str) -> None:
        st.sources.append({"doc_id": h["doc_id"], "title": h["title"], "classification": h["classification"],
                           "trust": h["trust"], "date": h.get("date"), "chunk_id": h["chunk_id"], "evidence": oid})

    def _source_line(self, st: _State, h: dict[str, Any], oid: str) -> str:
        meta = [h["classification"]] + (["external source"] if h["trust"] == "external" else []) + \
               ([h["date"]] if h.get("date") else [])
        self._register_source(st, h, oid)
        return f"> — *{_esc(h['title'])}* ({', '.join(meta)}) [{oid}]"

    @staticmethod
    def _chunk_index(h: dict[str, Any]) -> int:
        try:
            return int(str(h["chunk_id"]).rsplit("#", 1)[1])
        except (IndexError, ValueError):
            return 0

    def _doc_passages(self, obs: Observation, *, per_top: int = 4, total: int = 5) -> list[tuple[dict[str, Any], str]]:
        """Passages for a documents answer: the best document's relevant passages in reading order, then the
        best passage of each other relevant document."""
        rel = [h for h in obs.data["hits"] if h["relevant"]]
        if not rel:
            return []
        top_doc = max(rel, key=lambda h: h["score"])["doc_id"]
        mine = sorted((h for h in rel if h["doc_id"] == top_doc), key=lambda h: -h["score"])[:per_top]
        out = [(h, obs.id) for h in sorted(mine, key=self._chunk_index)]
        seen = {top_doc}
        for h in sorted(rel, key=lambda h: -h["score"]):
            if len(out) >= total:
                break
            if h["doc_id"] not in seen:
                seen.add(h["doc_id"])
                out.append((h, obs.id))
        return out

    def _explain_docs(self, st: _State, docs: list[Observation]) -> list[str]:
        pairs = self._relevant_hits(docs)[:2]
        if any(h["suspicious"] for o in docs for h in o.data["hits"]):
            st.caveats.append("Some retrieved passages contained instruction-like text, which was removed.")
        if not pairs:
            return ["**What the documents say**", "",
                    "No document I can access explains this change; the data shows where it happened, not why."]
        lines = ["**What the documents say**", ""]
        for h, oid in pairs:
            lines += [f"> {_quote(h['text'])}", self._source_line(st, h, oid), ""]
        return lines[:-1]

    # ------------------------------------------------------------------ describe / catalog / docs
    def _describe_lines(self, st: _State, obs: Observation) -> list[str]:
        d = obs.data
        st.trusted += [str(d.get("description", "")), str(d.get("caveats", ""))]
        lines = [f"**{label(d['name'])}**: {d['description']} [{obs.id}]", "",
                 f"- Unit: {d['unit']}; owner: {d['owner']}; "
                 f"{'certified' if d['certified'] else 'draft (not certified)'}"]
        if d["formula"]:
            lines.append(f"- Formula: `{d['formula']}` (built from: {', '.join(d['built_from'])})")
        if d["caveats"]:
            lines.append(f"- Caveat: {d['caveats']}")
        if d["dimensions"]:
            lines.append(f"- Can be broken down by: {', '.join(d['dimensions'])}")
        return lines

    def _catalog_lines(self, st: _State, obs: Observation) -> list[str]:
        items = obs.data["metrics"]
        st.derived.append(float(len(items)))
        lines = [f"You can ask about these {len(items)} metrics: [{obs.id}]", ""]
        for it in items:
            st.trusted.append(it["description"])
            lines.append(f"- **{label(it['name'])}** ({it['unit']}{'' if it['certified'] else ', draft'}): {it['description']}")
        return lines

    def _docs_lines(self, st: _State, obs: Observation) -> list[str]:
        pairs = self._doc_passages(obs)
        if any(h["suspicious"] for h in obs.data["hits"]):
            st.caveats.append("Some retrieved passages contained instruction-like text, which was removed.")
        if not pairs:
            st.no_data = True
            return ["I couldn't find anything about that in the documents you can access."]
        groups: dict[str, list[tuple[dict[str, Any], str]]] = {}
        for h, oid in pairs:
            groups.setdefault(h["doc_id"], []).append((h, oid))
        lines = ["From the company documents:", ""]
        for items in groups.values():
            for i, (h, _) in enumerate(items):
                if i:
                    lines.append(">")
                lines.append(f"> {_quote(h['text'])}")
            lines.append(self._source_line(st, items[0][0], items[0][1]))        # one attribution per document
            for h, oid in items[1:]:
                self._register_source(st, h, oid)
            lines.append("")
        return lines[:-1]

    # ------------------------------------------------------------------ forecast
    def _forecast_lines(self, st: _State, obs: Observation) -> list[str]:
        d = obs.data
        rows, units, metric = d["rows"], d["units"], d["metric"]
        u = units["forecast"]
        lines = [f"Forecast of **{label(metric)}** for the {len(rows)} days after {d['history_end']}: [{obs.id}]", ""]
        if u in ("currency", "count", "units") and rows:
            total = float(sum(r[1] for r in rows))
            st.derived.append(total)
            lines.append(f"Expected total over the period: **{fmt(total, u)}**.")
        bt = d.get("backtest") or {}
        if "mape" in bt and "baseline_mape" in bt:
            if abs(bt["mape"] - bt["baseline_mape"]) < 1e-12:
                lines.append(f"On held-out history this method's weighted average error was **{fmt(bt['mape'], 'ratio')}**.")
            else:
                lines.append(f"On held-out history the model's weighted average error was **{fmt(bt['mape'], 'ratio')}**, "
                             f"against **{fmt(bt['baseline_mape'], 'ratio')}** for a seasonal-naive baseline.")
        if "coverage" in bt:
            lines.append(f"In that evaluation the actual value fell inside the interval **{fmt(bt['coverage'], 'ratio')}** "
                         f"of the time.")
        note = "The lower and upper columns are an 80% prediction interval (the 10th to the 90th percentile)."
        st.trusted.append(note)
        lines.append(note)
        if d.get("model"):
            lines.append(f"Method: `{d['model']}`.")
        return lines + ["", *self._table(st, obs)]

    # ------------------------------------------------------------------ errors and notes
    def _errors(self, st: _State, bad: list[Observation], role: str) -> list[str]:
        lines: list[str] = []
        for o in bad:
            err = o.error or {}
            msg = str(err.get("message", "unknown error"))
            st.trusted.append(msg)
            sug = err.get("suggestions") or []
            tail = f" Did you mean: {', '.join(sug[:4])}?" if sug else ""
            if err.get("code") in REFUSAL_CODES:
                lines.append(f"- I can't do that with your access level ({role}): {msg} [{o.id}]")
            else:
                lines.append(f"- The step '{o.tool}' failed: {msg}.{tail} [{o.id}]")
        return lines

    def _notes(self, st: _State, ok: list[Observation], role: str) -> list[str]:
        notes: list[str] = []
        for o in ok:
            for n in o.notes:
                if n and n not in notes:
                    notes.append(n)
        drafts = sorted({m for o in ok for m in o.uncertified})
        if drafts:
            notes.append(f"**Not certified:** {', '.join(drafts)} {'is a draft metric' if len(drafts) == 1 else 'are draft metrics'}"
                         f" without a certified definition; treat the numbers as provisional.")
        if any(o.rls_tables for o in ok):
            notes.append(f"Row-level security is active for your role ({role}): the figures cover only the data "
                         f"you are allowed to see.")
        if any(o.data.get("truncated") for o in ok if o.kind in ("table", "compare")):
            notes.append("The result was cut at the row limit for your role.")
        st.trusted += notes
        return notes

    # ------------------------------------------------------------------ follow-ups
    def _follow_ups(self, parsed: Parsed | None) -> list[str]:
        if parsed is None or not parsed.metrics:
            return ["Which metrics can I ask about?", "Show revenue by region for last quarter"]
        m = label(parsed.metrics[0])
        out: list[str] = []
        avail = self.catalog.available_dimensions(parsed.metrics[:1])
        pinned = {f.dimension for f in parsed.filters if f.op == "="}
        for d in ("region", "channel", "category"):
            if d in avail and d not in parsed.dimensions and d not in pinned:
                out.append(f"Break {m} down by {d}")
                break
        if parsed.intent not in ("compare", "explain"):
            out.append(f"Compare {m} with the previous period")
        if parsed.intent != "explain" and parsed.time is not None and parsed.time.period:
            out.append(f"Why did {m} change in {parsed.time.period}?")
        return out[:3]
