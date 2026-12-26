import json

import numpy as np
import pytest

from agentcore.agent import ReActAgent, build_system_prompt, generate_agent_dataset
from agentcore.chain import ScriptedChatModel
from agentcore.tools import calculator, generate_synthetic_prices, make_stock_tools, safe_eval, tool
from agentcore.tools import indicators as ind


@pytest.fixture
def stock_tools(tmp_path):
    generate_synthetic_prices(tmp_path / "ALPHA.csv", days=120, seed=1)
    generate_synthetic_prices(tmp_path / "BETA.csv", days=120, seed=2)
    return [calculator, *make_stock_tools(tmp_path)]


def test_indicators_on_known_series():
    up = np.arange(1, 40, dtype=float)
    assert ind.rsi(up) == 100.0
    assert ind.sma(np.array([1, 2, 3, 4.0]), 2).tolist() == [1.5, 2.5, 3.5]
    dd, peak, trough = ind.max_drawdown(np.array([100, 120, 60, 90.0]))
    assert dd == pytest.approx(-0.5) and (peak, trough) == (1, 2)
    zigzag = np.array([10, 11] * 30, dtype=float)
    assert 40 < ind.rsi(zigzag) < 60


def test_calculator_is_safe():
    assert safe_eval("(182.5-170)/170*100") == pytest.approx(7.3529, rel=1e-4)
    assert safe_eval("2^10") == 1024
    for bad in ("__import__('os')", "open('x')", "9**999999", "[1,2]"):
        with pytest.raises(Exception):
            safe_eval(bad)


def test_tool_signature_coercion_and_errors():
    @tool
    def add(a: int, b: int = 1) -> int:
        """Add numbers."""
        return a + b

    assert add.signature() == "add(a: int, b: int = 1)"
    assert add.invoke({"a": "2", "b": "3"}) == 5
    assert add.invoke("4") == 5
    assert "error" in json.loads(add.run({"c": 1}))


def test_stock_tools_return_expected_fields(stock_tools):
    tools = {t.name: t for t in stock_tools}
    rsi = json.loads(tools["rsi"].run({"symbol": "alpha"}))
    assert rsi["symbol"] == "ALPHA" and 0 <= rsi["rsi"] <= 100 and rsi["signal"] in ("overbought", "oversold", "neutral")
    assert json.loads(tools["list_symbols"].run({}))["symbols"] == ["ALPHA", "BETA"]
    err = json.loads(tools["macd"].run({"symbol": "NOPE"}))
    assert "No price data for NOPE" in err["error"]


def test_react_agent_runs_tool_loop_and_remembers_thread(stock_tools):
    replies = iter([
        'Thought: need RSI\nAction: rsi\nAction Input: {"symbol": "ALPHA"}',
        "Final Answer: ALPHA RSI is fine.",
        "Final Answer: second turn",
    ])
    llm = ScriptedChatModel(lambda msgs: next(replies))
    agent = ReActAgent(llm, stock_tools)
    assert agent.chat("rsi of alpha?", thread_id="t") == "ALPHA RSI is fine."
    second_call = llm.calls[1]
    assert second_call[-1].role == "observation" and '"symbol": "ALPHA"' in second_call[-1].content
    assert agent.chat("and now?", thread_id="t") == "second turn"
    # previous turn is in history, scratchpad from the previous turn is not
    assert [m.role for m in llm.calls[2]] == ["system", "user", "assistant", "user"]


def test_agent_stops_at_max_iterations_and_handles_unknown_tool(stock_tools):
    llm = ScriptedChatModel(["Action: teleport\nAction Input: {}"])
    agent = ReActAgent(llm, stock_tools, max_iterations=2)
    events = list(agent.stream("go"))
    observations = [e["tools"]["scratchpad"][-1].content for e in events if "tools" in e]
    assert "unknown tool teleport" in observations[0]
    assert "step limit" in agent.graph.get_state({"thread_id": "default"})["state"]["messages"][-1].content


def test_synthetic_data_matches_agent_prompt_and_tool_outputs(stock_tools):
    data = generate_agent_dataset(stock_tools, n=50, seed=0)
    prompt = build_system_prompt(stock_tools)
    for ex in data:
        msgs = ex["messages"]
        assert msgs[0]["content"] == prompt
        assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"].startswith("Final Answer: ")
        for m in msgs:
            if m["role"] == "observation":
                json.loads(m["content"])
