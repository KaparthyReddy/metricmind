import pytest
from docs_fixtures import doc_index, doc_store, embedder  # noqa: F401
from test_agent import make_agent  # noqa: F401

from metricmind.governance import Principal

pytest.importorskip("langgraph")
from metricmind.agents.graph import ask_with_graph  # noqa: E402

ANN = Principal("ann", "analyst")


@pytest.mark.parametrize("question", ["revenue by region in 2025", "why did online orders in EMEA drop in August 2025",
                                      "what is the returns policy", "units per order by region"])
def test_the_graph_gives_the_same_answer_as_the_sequential_agent(make_agent, question):
    agent = make_agent()
    seq, via = agent.ask(question, ANN), ask_with_graph(agent, question, ANN)
    assert (via.text, via.status, via.intent, via.verified) == (seq.text, seq.status, seq.intent, seq.verified)


def test_early_exits_work_in_the_graph(make_agent):
    a = ask_with_graph(make_agent(), "", ANN)
    assert a.status == "clarify" and "empty" in a.text
