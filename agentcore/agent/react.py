"""ReAct (Reason + Act) agent implemented as a StateGraph:

    START -> prepare -> agent --(tool call)--> tools -> agent ... --(final answer)--> END
"""

import json
from typing import Annotated, Any, Iterator, TypedDict

from ..chain.messages import Message, assistant, observation, system, user
from ..chain.parsers import AgentAction, AgentFinish, ReActOutputParser
from ..graph import END, START, MemorySaver, StateGraph, add_messages
from ..rag.vectorstore import format_docs

AGENT_NAME = "StockMind"


def build_system_prompt(tools, context: str | None = None, name: str = AGENT_NAME) -> str:
    """Shared by inference and synthetic-data generation so the model sees the exact
    format it was trained on."""
    lines = [f"You are {name}, an AI stock analysis agent. Use a tool when you need data or facts.", "Tools:"]
    lines += [f"- {t.signature()}: {t.short_description}" for t in tools]
    lines.append("To use a tool reply:\nThought: <reasoning>\nAction: <tool name>\nAction Input: <JSON arguments>")
    lines.append("When you know the answer reply:\nFinal Answer: <answer>")
    if context:
        lines.append("Context:\n" + context)
    return "\n".join(lines)


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]  # conversation: user questions + final answers
    scratchpad: list  # this turn's Thought/Action/Observation messages
    action: Any  # pending AgentAction, if any
    iterations: int
    context: str  # optional pre-retrieved RAG context


class ReActAgent:
    def __init__(self, llm, tools, retriever=None, max_iterations: int = 5, history_window: int = 3,
                 checkpointer=None, name: str = AGENT_NAME):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.retriever = retriever  # if set, context is retrieved up-front (classic RAG)
        self.max_iterations = max_iterations
        self.history_window = history_window
        self.name = name
        self.parser = ReActOutputParser()
        self.graph = self._build(checkpointer if checkpointer is not None else MemorySaver())

    def _build(self, checkpointer):
        g = StateGraph(AgentState)
        g.add_node("prepare", self._prepare)
        g.add_node("agent", self._agent)
        g.add_node("tools", self._run_tool)
        g.add_edge(START, "prepare")
        g.add_edge("prepare", "agent")
        g.add_conditional_edges("agent", self._route, {"tools": "tools", "end": END})
        g.add_edge("tools", "agent")
        return g.compile(checkpointer=checkpointer, recursion_limit=2 * self.max_iterations + 4)

    def _prepare(self, state):
        update = {"scratchpad": [], "action": None, "iterations": 0, "context": ""}
        if self.retriever is not None:
            question = state["messages"][-1].content
            update["context"] = format_docs(self.retriever.invoke(question))
        return update

    def prompt_messages(self, state) -> list[Message]:
        history = state["messages"][-self.history_window:] if self.history_window else state["messages"][-1:]
        sys_msg = system(build_system_prompt(self.tools.values(), state.get("context") or None, self.name))
        return [sys_msg, *history, *state.get("scratchpad", [])]

    def _agent(self, state):
        text = self.llm.invoke(self.prompt_messages(state)).content
        step = self.parser.parse(text)
        iterations = state.get("iterations", 0) + 1
        if isinstance(step, AgentAction) and iterations <= self.max_iterations:
            return {"scratchpad": [*state.get("scratchpad", []), assistant(text.strip())],
                    "action": step, "iterations": iterations}
        if isinstance(step, AgentFinish):
            answer = step.output
        else:
            answer = "I could not finish within the step limit. Please rephrase or narrow the question."
        return {"messages": [assistant(answer)], "action": None, "iterations": iterations}

    @staticmethod
    def _route(state) -> str:
        return "tools" if state.get("action") is not None else "end"

    def _run_tool(self, state):
        action: AgentAction = state["action"]
        tool = self.tools.get(action.tool)
        if tool is None:
            result = json.dumps({"error": f"unknown tool {action.tool}. Available: {', '.join(self.tools)}"})
        else:
            result = tool.run(action.tool_input)
        return {"scratchpad": [*state.get("scratchpad", []), observation(result)], "action": None}

    def chat(self, text: str, thread_id: str = "default") -> str:
        state = self.graph.invoke({"messages": [user(text)]}, {"thread_id": thread_id})
        return state["messages"][-1].content

    def stream(self, text: str, thread_id: str = "default") -> Iterator[dict]:
        """Yield graph events ``{node: update}`` (thoughts, tool calls, observations, answer)."""
        yield from self.graph.stream({"messages": [user(text)]}, {"thread_id": thread_id})

    def reset(self, thread_id: str = "default"):
        self.graph.checkpointer.delete(thread_id)
