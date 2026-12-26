"""Tour of the building blocks. Runs without a trained model (uses a scripted LLM),
or with your trained BitNet model if checkpoints/model.pt exists.

    python examples/building_blocks.py
"""

import sys
from pathlib import Path
from typing import Annotated, TypedDict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentcore.app import Paths, build_tools
from agentcore.chain import ChatPromptTemplate, ScriptedChatModel, StrOutputParser
from agentcore.graph import END, START, MemorySaver, StateGraph, add_messages
from agentcore.rag import VectorStore, format_docs

paths = Paths()

# 1) Chains: prompt | llm | parser
llm = ScriptedChatModel(lambda msgs: f"(echo) {msgs[-1].content}")
if paths.model.exists():
    from agentcore.chain import BitNetChatModel

    llm = BitNetChatModel.from_checkpoint(paths.model, temperature=0.0)
prompt = ChatPromptTemplate.from_messages([("system", "You are a helpful analyst."), ("user", "{question}")])
chain = prompt | llm | StrOutputParser()
print("chain ->", chain.invoke({"question": "What is the RSI of ALPHA?"}))

# 2) Classic RAG: retrieve -> stuff context into the prompt -> generate
store = VectorStore.load(paths.store)
retriever = store.as_retriever(k=2)
rag_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using the context.\nContext:\n{context}"),
    ("user", "{question}"),
])
rag_chain = {"context": retriever | format_docs, "question": lambda q: q} | rag_prompt
messages = rag_chain.invoke("What is a stop loss?")
print("\nRAG prompt ->\n", messages[0].content[:300], "...")


# 3) StateGraph: a tiny multi-step workflow with a loop and memory
class S(TypedDict, total=False):
    log: Annotated[list, add_messages]
    tries: int


g = StateGraph(S)
g.add_node("work", lambda s: {"tries": s.get("tries", 0) + 1, "log": f"attempt {s.get('tries', 0) + 1}"})
g.add_node("report", lambda s: {"log": "finished"})
g.add_edge(START, "work")
g.add_conditional_edges("work", lambda s: "retry" if s["tries"] < 3 else "ok", {"retry": "work", "ok": "report"})
g.add_edge("report", END)
graph = g.compile(checkpointer=MemorySaver())
print("\ngraph ->", graph.invoke({"tries": 0}, {"thread_id": "demo"})["log"])
print(graph.draw_mermaid())

# 4) Tools the agent can call
tools = {t.name: t for t in build_tools(paths)}
print("\ntools ->", tools["rsi"].run({"symbol": "ALPHA"}))
print("tools ->", tools["calculator"].run({"expression": "250*1.08"}))
