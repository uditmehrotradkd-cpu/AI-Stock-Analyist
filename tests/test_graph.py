import operator
from typing import Annotated, TypedDict

import pytest

from agentcore.graph import END, START, FileSaver, GraphRecursionError, MemorySaver, StateGraph, add_messages


class State(TypedDict, total=False):
    log: Annotated[list, add_messages]
    total: Annotated[int, operator.add]
    count: int


def counter_graph(limit=3, **compile_kw):
    g = StateGraph(State)
    g.add_node("inc", lambda s: {"count": s.get("count", 0) + 1, "log": f"inc{s.get('count', 0) + 1}"})
    g.add_node("done", lambda s: {"log": "done"})
    g.add_edge(START, "inc")
    g.add_conditional_edges("inc", lambda s: "again" if s["count"] < limit else "stop", {"again": "inc", "stop": "done"})
    g.add_edge("done", END)
    return g.compile(**compile_kw)


def test_loop_with_conditional_edges_and_reducers():
    out = counter_graph().invoke({"count": 0})
    assert out["count"] == 3
    assert out["log"] == ["inc1", "inc2", "inc3", "done"]


def test_stream_yields_node_updates_in_order():
    events = list(counter_graph(limit=2).stream({"count": 0}))
    assert [next(iter(e)) for e in events] == ["inc", "inc", "done"]


def test_recursion_limit():
    with pytest.raises(GraphRecursionError):
        counter_graph(limit=100).invoke({"count": 0}, {"recursion_limit": 5})


def test_parallel_fan_out_merges_with_reducer():
    g = StateGraph(State)
    g.add_node("a", lambda s: {"total": 1})
    g.add_node("b", lambda s: {"total": 10})
    g.add_node("join", lambda s: {"log": f"total={s['total']}"})
    for n in ("a", "b"):
        g.add_edge(START, n)
        g.add_edge(n, "join")
    g.add_edge("join", END)
    out = g.compile().invoke({"total": 0})
    assert out["total"] == 11 and out["log"] == ["total=11"]  # join runs once


def test_checkpointer_keeps_state_per_thread(tmp_path):
    for saver in (MemorySaver(), FileSaver(tmp_path)):
        graph = counter_graph(limit=1, checkpointer=saver)
        graph.invoke({"count": 0}, {"thread_id": "t1"})
        out = graph.invoke({"count": 0}, {"thread_id": "t1"})
        assert out["log"] == ["inc1", "done", "inc1", "done"]
        assert graph.invoke({"count": 0}, {"thread_id": "t2"})["log"] == ["inc1", "done"]


def test_interrupt_before_then_human_edit_and_resume():
    graph = counter_graph(limit=5, checkpointer=MemorySaver(), interrupt_before=["done"])
    cfg = {"thread_id": "h"}
    out = graph.invoke({"count": 4}, cfg)
    assert out["log"] == ["inc5"]
    assert graph.get_state(cfg)["next"] == ["done"]
    graph.update_state(cfg, {"log": "approved"})
    final = graph.invoke(None, cfg)
    assert final["log"] == ["inc5", "approved", "done"]
    with pytest.raises(ValueError):
        graph.invoke(None, cfg)


def test_compile_validates_graph():
    g = StateGraph(State)
    g.add_node("a", lambda s: None)
    g.add_edge(START, "a")
    with pytest.raises(ValueError):
        g.compile()  # "a" has no outgoing edge
    g.add_edge("a", "missing")
    with pytest.raises(ValueError):
        g.compile()
