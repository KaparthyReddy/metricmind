import pytest
from pydantic import BaseModel

from metricmind.agents import Executor, Observation, Plan, ToolCall
from metricmind.agents.tools import Tool
from metricmind.errors import InvalidQuery, PolicyViolation


class Args(BaseModel):
    n: int = 0
    kind: str = "table"


def make_obs(kind="table", ok=True):
    return Observation(id="", step="", tool="t", kind=kind, ok=ok, summary="s")


def tool(name, fn):
    return Tool(name, "d", Args, fn)


def plan(*calls):
    return Plan(intent="metric", steps=[ToolCall(id=f"s{i}", tool=t, args=a) for i, (t, a) in enumerate(calls, 1)])


def test_evidence_ids_follow_the_kind():
    tools = {"t": tool("t", lambda ctx, a: make_obs(a.kind))}
    res = Executor(tools).run(None, plan(("t", {"kind": "table"}), ("t", {"kind": "docs"}), ("t", {"kind": "table"}),
                                         ("t", {"kind": "compare"}), ("t", {"kind": "definition"})))
    assert [o.id for o in res.observations] == ["q1", "d1", "q2", "c1", "m1"]
    assert [o.step for o in res.observations] == ["s1", "s2", "s3", "s4", "s5"]


class FixingRepairer:
    def __init__(self):
        self.calls = []

    def repair(self, call, error, ctx):
        self.calls.append((call.args, error["code"]))
        return ToolCall(id=call.id, tool=call.tool, args={"n": call.args["n"] + 1})


def test_recoverable_errors_are_repaired():
    def fn(ctx, a):
        if a.n < 2:
            raise InvalidQuery(f"n={a.n} is too small")
        return make_obs()

    rep = FixingRepairer()
    res = Executor({"t": tool("t", fn)}).run(None, plan(("t", {"n": 0})), rep)
    assert res.observations[0].ok and res.observations[0].id == "q1"
    assert [c[0] for c in rep.calls] == [{"n": 0}, {"n": 1}] and len(res.repairs) == 2 and "too small" in res.repairs[0]


def test_repairs_are_bounded():
    rep = FixingRepairer()
    res = Executor({"t": tool("t", lambda ctx, a: (_ for _ in ()).throw(InvalidQuery("never fine")))}, max_repairs=2) \
        .run(None, plan(("t", {"n": 0})), rep)
    o = res.observations[0]
    assert not o.ok and o.id == "e1" and len(rep.calls) == 2


def test_governance_errors_are_never_repaired():
    rep = FixingRepairer()
    res = Executor({"t": tool("t", lambda ctx, a: (_ for _ in ()).throw(PolicyViolation("no")))}).run(None, plan(("t", {})), rep)
    assert not res.observations[0].ok and rep.calls == [] and res.repairs == []


def test_a_repairer_that_gives_up_ends_the_loop():
    class GiveUp:
        def repair(self, call, error, ctx):
            return None

    res = Executor({"t": tool("t", lambda ctx, a: (_ for _ in ()).throw(InvalidQuery("x")))}).run(None, plan(("t", {})), GiveUp())
    assert not res.observations[0].ok and res.repairs == []


def test_without_a_repairer_errors_are_final():
    res = Executor({"t": tool("t", lambda ctx, a: (_ for _ in ()).throw(InvalidQuery("x")))}).run(None, plan(("t", {})))
    assert not res.observations[0].ok


def test_step_budget():
    tools = {"t": tool("t", lambda ctx, a: make_obs())}
    res = Executor(tools, max_steps=3).run(None, plan(*[("t", {})] * 10))
    assert len(res.observations) == 3 and res.truncated
    assert not Executor(tools, max_steps=10).run(None, plan(*[("t", {})] * 10)).truncated


def test_time_budget():
    ticks = iter(range(0, 1000, 10))
    tools = {"t": tool("t", lambda ctx, a: make_obs())}
    res = Executor(tools, max_seconds=25, clock=lambda: next(ticks)).run(None, plan(*[("t", {})] * 6))
    assert 1 <= len(res.observations) < 6 and res.stopped and "time budget" in res.stopped


def test_one_failing_step_does_not_stop_the_plan():
    def fn(ctx, a):
        if a.n == 1:
            raise RuntimeError("crash")
        return make_obs()

    res = Executor({"t": tool("t", fn)}).run(None, plan(("t", {"n": 0}), ("t", {"n": 1}), ("t", {"n": 2})))
    assert [o.ok for o in res.observations] == [True, False, True]
    assert [o.id for o in res.observations] == ["q1", "e1", "q2"]


def test_plans_validate_their_step_ids():
    with pytest.raises(ValueError, match="unique"):
        Plan(intent="metric", steps=[ToolCall(id="s1", tool="a"), ToolCall(id="s1", tool="b")])
    with pytest.raises(ValueError):
        ToolCall(id="Bad Id", tool="a")
    with pytest.raises(ValueError):
        Plan(intent="telepathy")
