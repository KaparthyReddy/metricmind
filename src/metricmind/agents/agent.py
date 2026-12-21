"""The Agent: a question goes in, a verified, cited answer comes out.

The work is done by named stages (screen, understand, plan, execute, compose, summarize, finalize) that
operate on a Run. `ask()` runs them in order; `graph.py` runs the same stages as a LangGraph. Every stage is
a no-op once an earlier stage has produced the answer (an early exit), and an unexpected exception anywhere
becomes a clean error answer plus an audit record, never a stack trace for the user."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Callable

from ..catalog import Catalog
from ..config import Settings, get_settings
from ..errors import LLMError
from ..governance import Guard, Principal
from ..governance.docs_guard import DocsGuard
from ..governance.guard import new_request_id
from ..llm import LLM
from ..logging import bind, clear, get_logger
from .answer import Answer
from .composer import Composed, Composer
from .executor import ExecutionResult, Executor
from .llm_roles import LLMSummarizer, LLMUnderstander
from .memory import SessionMemory, is_followup, merge_followup, spec_from_parsed
from .models import Observation, Plan
from .nlu import Lexicon, Parsed, parse_question
from .planner import PlanContext, build_plan
from .ports import ForecastProvider
from .repair import HeuristicRepairer
from .screen import screen_question
from .tools import ToolContext
from .verifier import VerificationReport, verify, verify_summary

log = get_logger("metricmind.agent")

SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SUMMARY_INTENTS = frozenset({"metric", "rank", "compare", "explain", "forecast"})
REMEMBER_STATUS = frozenset({"ok", "partial", "no_data"})
DATA_KINDS = ("table", "compare", "forecast")
MAX_EVIDENCE_ROWS = 200


@dataclass
class Run:
    question: str
    principal: Principal
    session: str | None
    on_step: Callable[[Observation], None] | None
    request_id: str
    started: float
    as_of: date
    flagged: bool = False
    notes: list[str] = field(default_factory=list)
    parsed: Parsed | None = None
    understood_by: str = "heuristic"
    plan: Plan | None = None
    result: ExecutionResult | None = None
    composed: Composed | None = None
    report: VerificationReport | None = None
    summary: str = ""
    summary_info: dict[str, Any] = field(default_factory=dict)
    narrative: str = "deterministic"
    verified: bool = True
    answer: Answer | None = None


class Agent:
    def __init__(self, *, guard: Guard, catalog: Catalog | None = None, docs: DocsGuard | None = None,
                 settings: Settings | None = None, llm: LLM | None = None,
                 forecaster: ForecastProvider | None = None, memory: SessionMemory | None = None,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        from .memory import InMemoryStore

        self.guard = guard
        self.catalog = catalog or guard.catalog
        self.docs = docs
        self.settings = settings or get_settings()
        self.llm = llm
        self.forecaster = forecaster
        self.memory = memory if memory is not None else SessionMemory(InMemoryStore(), max_turns=self.settings.memory_turns)
        self.clock = clock
        self.lexicon = Lexicon(self.catalog)
        self.repairer = HeuristicRepairer(self.catalog)
        s = self.settings
        self.executor = Executor(max_steps=s.agent_max_steps, max_repairs=s.agent_max_repairs, max_seconds=s.agent_timeout_s)

    # ------------------------------------------------------------------ public API
    def ask(self, question: str, principal: Principal, *, session: str | None = None,
            on_step: Callable[[Observation], None] | None = None) -> Answer:
        run: Run | None = None
        try:
            run = self.new_run(question, principal, session=session, on_step=on_step)
            bind(request_id=run.request_id, user=principal.user, role=principal.role)
            for _, stage in self.stages():
                stage(run)
            assert run.answer is not None
            return run.answer
        except Exception:  # noqa: BLE001 - the user gets a clean error, the operator gets the log
            log.exception("the agent failed")
            return self._crash(run, question, principal)
        finally:
            clear()

    def new_run(self, question: str, principal: Principal, *, session: str | None = None,
                on_step: Callable[[Observation], None] | None = None) -> Run:
        return Run(question=question or "", principal=principal, session=session, on_step=on_step,
                   request_id=new_request_id(), started=self.clock(), as_of=self.guard.wh.as_of())

    def stages(self) -> list[tuple[str, Callable[[Run], None]]]:
        return [("screen", self.stage_screen), ("understand", self.stage_understand), ("plan", self.stage_plan),
                ("execute", self.stage_execute), ("compose", self.stage_compose),
                ("summarize", self.stage_summarize), ("finalize", self.stage_finalize)]

    # ------------------------------------------------------------------ stages
    def stage_screen(self, run: Run) -> None:
        if run.session is not None and not SESSION_RE.match(run.session):
            run.answer = self._early(run, "clarify", "That session id is not valid: use up to 64 letters, digits, "
                                                       "'-' or '_'.", status="error")
            return
        s = screen_question(run.question, self.settings.agent_max_question_chars)
        if s.problem:
            run.answer = self._early(run, "clarify", s.problem, status="clarify")
            return
        run.question, run.flagged = s.text, s.flagged
        if s.flagged:
            run.notes.append("the question contained instruction-like text, so the language model was not used for it")

    def stage_understand(self, run: Run) -> None:
        if run.answer is not None:
            return
        heuristic = parse_question(run.question, self.catalog, run.as_of, self.lexicon)
        prev = None
        if self.memory is not None and run.session:
            prev = self.memory.last_spec(run.principal.user, run.session)

        if prev and is_followup(heuristic, prev):
            run.parsed, run.understood_by = merge_followup(prev, heuristic), "heuristic+memory"
            return

        mode = self.settings.agent_llm_mode
        want_llm = (self.llm is not None and mode != "never" and not run.flagged
                    and (mode == "always" or (not heuristic.metrics and heuristic.intent == "docs")))
        if want_llm:
            assert self.llm is not None
            try:
                run.parsed = LLMUnderstander(self.llm, self.catalog).understand(run.question, run.as_of, prev)
                run.understood_by = f"llm:{self.llm.name}"
                return
            except LLMError as e:
                log.warning("the model's interpretation was not usable: %s", e.message)
                if not self.settings.llm_fallback:
                    run.answer = self._early(run, "clarify", f"I could not interpret the question with the language "
                                                             f"model: {e.message}", status="error")
                    return
                run.notes.append("the language model could not be used for this question, so the built-in parser was used")
                run.understood_by = "heuristic (model unavailable)"
        run.parsed = heuristic

    def stage_plan(self, run: Run) -> None:
        if run.answer is not None:
            return
        assert run.parsed is not None
        run.plan = build_plan(run.parsed, self.catalog, PlanContext(
            as_of=run.as_of, has_docs=self.docs is not None, has_forecaster=self.forecaster is not None))

    def stage_execute(self, run: Run) -> None:
        if run.answer is not None:
            return
        assert run.plan is not None
        s = self.settings
        ctx = ToolContext(principal=run.principal, guard=self.guard, catalog=self.catalog, as_of=run.as_of,
                          docs=self.docs, forecaster=self.forecaster, request_id=run.request_id,
                          question=run.question, doc_min_dense=s.doc_min_dense, doc_min_bm25=s.doc_min_bm25)
        run.result = self.executor.run(ctx, run.plan, self.repairer, on_step=run.on_step)

    def stage_compose(self, run: Run) -> None:
        if run.answer is not None:
            return
        assert run.plan is not None and run.result is not None
        obs = run.result.observations
        extra = [*run.notes, *[f"adjusted: {a}" for a in run.result.adjustments]]
        if run.result.truncated:
            extra.append("the plan was longer than the step budget, so the last steps were skipped")
        if run.result.stopped:
            extra.append(run.result.stopped)

        composer = Composer(self.catalog)
        composed = composer.compose(question=run.question, parsed=run.parsed, plan=run.plan, observations=obs,
                                    role=run.principal.role, as_of=run.as_of, extra_assumptions=extra)
        report = verify(composed.text, obs, derived=composed.derived, question=run.question,
                        trusted_text=composed.trusted_text)
        if not report.ok:
            log.error("a composed answer failed verification", extra={"unsupported": report.unsupported,
                                                                      "bad_citations": report.bad_citations})
            lines = ["I computed an answer but could not verify every figure in it against the data, so I am not "
                     "showing it. The evidence it was built from is below.", "", *composer.evidence_only(obs),
                     f"_Data as of {run.as_of.isoformat()}_"]
            composed = replace(composed, text="\n".join(lines), status="error")
            run.verified = False
        run.composed, run.report = composed, report

    def stage_summarize(self, run: Run) -> None:
        s = self.settings
        c = run.composed
        if (run.answer is not None or c is None or run.plan is None or self.llm is None or not s.agent_llm_summary
                or run.flagged or not run.verified or c.status not in ("ok", "partial")
                or run.plan.intent not in SUMMARY_INTENTS):
            return
        assert run.result is not None
        try:
            text = LLMSummarizer(self.llm).summarize(run.question, c.text)
        except LLMError as e:
            run.summary_info = {"accepted": False, "issues": [e.message]}
            return
        rep = verify_summary(text, run.result.observations, derived=c.derived, question=run.question,
                             trusted_text=c.trusted_text)
        issues = [*rep.issues, *[f"unsupported number: {u['text']}" for u in rep.unsupported],
                  *[f"unknown citation: {b}" for b in rep.bad_citations]]
        run.summary_info = {"accepted": rep.ok, "issues": issues}
        if rep.ok:
            run.summary, run.narrative = text, "llm"

    def stage_finalize(self, run: Run) -> None:
        if run.answer is None:
            run.answer = self._build_answer(run)
        run.answer.elapsed_ms = round((self.clock() - run.started) * 1000, 2)
        self._remember(run)
        self._audit(run)

    # ------------------------------------------------------------------ building the answer
    def _early(self, run: Run, intent: str, text: str, *, status: str) -> Answer:
        return Answer(question=run.question[:500], intent=intent, status=status, text=text,
                      request_id=run.request_id, role=run.principal.role, as_of=run.as_of.isoformat(), summary=text,
                      understood_by="-")

    @staticmethod
    def _evidence(observations: list[Observation]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for o in observations:
            item: dict[str, Any] = {
                "id": o.id, "step": o.step, "tool": o.tool, "kind": o.kind, "ok": o.ok, "summary": o.summary,
                "uncertified": o.uncertified,
                "queries": [{"sql": q.get("sql"), "params": q.get("params", []), "tables": q.get("tables", []),
                             "row_filters": q.get("row_filters", []), "period": q.get("period")} for q in o.queries]}
            if o.error:
                item["error"] = {"code": o.error.get("code"), "message": o.error.get("message")}
            if o.ok and o.kind in DATA_KINDS:
                d = o.data
                item["data"] = {k: d[k] for k in ("columns", "units", "roles", "filters") if k in d}
                item["data"]["rows"] = d["rows"][:MAX_EVIDENCE_ROWS]
                item["data"]["truncated"] = len(d["rows"]) > MAX_EVIDENCE_ROWS
            out.append(item)
        return out

    def _build_answer(self, run: Run) -> Answer:
        c, res, plan = run.composed, run.result, run.plan
        assert c is not None and res is not None and plan is not None
        text = c.text
        if run.summary:
            text = (f"**Summary** _(written by the language model; every figure verified)_\n\n{run.summary}\n\n---\n\n"
                    f"{c.text}")
        purposes = {s.id: s.purpose for s in plan.steps}
        verification = {**(run.report.to_dict() if run.report else {}), "summary": run.summary_info}
        return Answer(
            question=run.question[:500], intent=plan.intent, status=c.status, text=text, request_id=run.request_id,
            role=run.principal.role, as_of=run.as_of.isoformat(), summary=run.summary or c.summary,
            evidence=self._evidence(res.observations), sources=c.sources, assumptions=c.assumptions,
            caveats=c.caveats, follow_ups=c.follow_ups,
            steps=[{"id": o.id, "step": o.step, "tool": o.tool, "kind": o.kind, "ok": o.ok,
                    "summary": o.summary, "purpose": purposes.get(o.step, "")} for o in res.observations],
            repairs=res.repairs, verified=run.verified, verification=verification, narrative=run.narrative,
            understood_by=run.understood_by, plan=plan.model_dump(mode="json"))

    # ------------------------------------------------------------------ side effects
    def _remember(self, run: Run) -> None:
        try:
            a = run.answer
            if (self.memory is None or not run.session or a is None or run.parsed is None or not run.parsed.metrics
                    or a.status not in REMEMBER_STATUS):
                return
            self.memory.remember(run.principal.user, run.session, run.question, a.intent, spec_from_parsed(run.parsed))
        except Exception:  # noqa: BLE001 - memory must never break an answer
            log.exception("could not store the session memory")

    def _audit(self, run: Run) -> None:
        a = run.answer
        if a is None:
            return
        try:
            self.guard.audit.record(
                request_id=run.request_id, user=run.principal.user, role=run.principal.role, action="ask",
                allowed=a.status in ("ok", "partial", "no_data", "clarify"),
                question=run.question[:500], intent=a.intent, status=a.status, understood_by=a.understood_by,
                narrative=a.narrative, flagged=run.flagged, session=bool(run.session),
                tools=[s.tool for s in run.plan.steps] if run.plan else [],
                evidence=[o.id for o in run.result.observations] if run.result else [],
                repairs=a.repairs, verified=a.verified,
                unsupported=len(run.report.unsupported) if run.report else 0, elapsed_ms=a.elapsed_ms)
        except Exception:  # noqa: BLE001
            log.exception("could not write the audit record")

    def _crash(self, run: Run | None, question: str, principal: Principal) -> Answer:
        rid = run.request_id if run else new_request_id()
        try:
            self.guard.audit.record(request_id=rid, user=principal.user, role=principal.role, action="ask",
                                    question=(question or "")[:500], allowed=False, error="internal_error")
        except Exception:  # noqa: BLE001
            log.exception("could not write the audit record")
        text = f"Something went wrong while answering your question. It has been logged (request id {rid})."
        return Answer(question=(question or "")[:500], intent="error", status="error", text=text, request_id=rid,
                      role=principal.role, as_of=run.as_of.isoformat() if run else "", summary=text, understood_by="-",
                      verified=False)
