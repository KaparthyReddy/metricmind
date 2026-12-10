"""Test helper: the whole question -> plan -> execute -> compose -> verify pipeline, without an Agent."""
from dataclasses import dataclass
from typing import Any

import pytest

from metricmind.agents import (Composed, Composer, ExecutionResult, Executor, Parsed, Plan, PlanContext, ToolContext,
                               VerificationReport, build_plan, parse_question, verify)
from metricmind.governance import Principal
from metricmind.governance.docs_guard import DocsGuard


@dataclass
class Out:
    parsed: Parsed
    plan: Plan
    result: ExecutionResult
    composed: Composed
    report: VerificationReport


def make_pipeline(guard, doc_index, policies, catalog, wh, forecaster=None):
    def run(question: str, role: str = "analyst", **_: Any) -> Out:
        as_of = wh.as_of()
        parsed = parse_question(question, catalog, as_of)
        plan = build_plan(parsed, catalog, PlanContext(as_of=as_of, has_docs=True, has_forecaster=forecaster is not None))
        docs = DocsGuard(index=doc_index, policies=policies, audit=guard.audit)
        ctx = ToolContext(principal=Principal("tester", role), guard=guard, catalog=catalog, as_of=as_of, docs=docs,
                          forecaster=forecaster, request_id="r", question=question)
        result = Executor().run(ctx, plan)
        composed = Composer(catalog).compose(question=question, parsed=parsed, plan=plan,
                                             observations=result.observations, role=role, as_of=as_of)
        report = verify(composed.text, result.observations, derived=composed.derived, question=question,
                        trusted_text=composed.trusted_text)
        return Out(parsed, plan, result, composed, report)
    return run


@pytest.fixture()
def pipeline(guard, doc_index, policies, catalog, wh):
    return make_pipeline(guard, doc_index, policies, catalog, wh)
