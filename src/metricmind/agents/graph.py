"""The same stages as a LangGraph. The graph is only an orchestrator: every node calls one of the Agent's
stage functions, so the answer is identical to Agent.ask (the tests compare them). Needs `pip install -e '.[graph]'`."""
from __future__ import annotations

from typing import Any, Callable

from ..errors import CatalogError
from ..governance import Principal
from .agent import Agent
from .answer import Answer
from .models import Observation


def build_graph(agent: Agent) -> Any:
    try:
        from typing import TypedDict

        from langgraph.graph import END, START, StateGraph
    except ImportError as e:
        raise CatalogError("LangGraph is not installed", suggestions=["pip install -e '.[graph]'"]) from e

    class State(TypedDict):
        run: Any

    def node(stage: Callable[[Any], None]) -> Callable[[State], dict]:
        def fn(state: State) -> dict:
            stage(state["run"])
            return {"run": state["run"]}
        return fn

    graph = StateGraph(State)
    names = [name for name, _ in agent.stages()]
    for name, stage in agent.stages():
        graph.add_node(name, node(stage))
    graph.add_edge(START, names[0])
    for a, b in zip(names, names[1:]):
        graph.add_edge(a, b)
    graph.add_edge(names[-1], END)
    return graph.compile()


def ask_with_graph(agent: Agent, question: str, principal: Principal, *, session: str | None = None,
                   on_step: Callable[[Observation], None] | None = None) -> Answer:
    app = build_graph(agent)
    run = agent.new_run(question, principal, session=session, on_step=on_step)
    out = app.invoke({"run": run})
    answer = out["run"].answer
    assert answer is not None
    return answer
