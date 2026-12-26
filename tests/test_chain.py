import pytest

from agentcore.chain import (
    AgentAction,
    AgentFinish,
    ChatPromptTemplate,
    JsonOutputParser,
    MessagesPlaceholder,
    PromptTemplate,
    ReActOutputParser,
    RunnablePassthrough,
    ScriptedChatModel,
    StrOutputParser,
    assistant,
    user,
)


def test_prompt_template_variables_partials_and_escaping():
    p = PromptTemplate("Explain {topic} to a {level} in {{json}}").partial(level="beginner")
    assert p.input_variables == ["topic"]
    assert p.invoke("RSI") == "Explain RSI to a beginner in {json}"
    with pytest.raises(KeyError):
        PromptTemplate("{a} {b}").format(a=1)


def test_chat_prompt_with_history_placeholder():
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You analyze {market}."),
        MessagesPlaceholder("history", optional=True),
        ("user", "{question}"),
    ])
    msgs = prompt.invoke({"market": "stocks", "question": "hi", "history": [user("a"), assistant("b")]})
    assert [m.role for m in msgs] == ["system", "user", "assistant", "user"]
    assert msgs[0].content == "You analyze stocks."
    assert len(prompt.invoke({"market": "x", "question": "q"})) == 2


def test_pipe_composition_with_dict_and_lambda():
    llm = ScriptedChatModel(lambda msgs: msgs[-1].content.upper())
    chain = {"q": RunnablePassthrough(), "n": len} | PromptTemplate("{q} ({n})") | llm | StrOutputParser()
    assert chain.invoke("abc") == "ABC (3)"
    assert list(chain.stream("x")) == ["X (1)"]
    assert RunnablePassthrough.assign(double=lambda d: d["v"] * 2).invoke({"v": 2}) == {"v": 2, "double": 4}


def test_json_parser_finds_nested_json():
    assert JsonOutputParser().invoke('Sure: {"a": {"b": "}"}, "c": [1]} done') == {"a": {"b": "}"}, "c": [1]}


def test_react_parser():
    p = ReActOutputParser()
    a = p.parse('Thought: need data\nAction: rsi\nAction Input: {"symbol": "ALPHA"}')
    assert isinstance(a, AgentAction) and a.tool == "rsi" and a.tool_input == {"symbol": "ALPHA"}
    raw = p.parse("Action: search_knowledge\nAction Input: beta")
    assert raw.tool_input == "beta"
    f = p.parse("Thought: done\nFinal Answer: It is 42.")
    assert isinstance(f, AgentFinish) and f.output == "It is 42."
    assert p.parse("just text").output == "just text"
