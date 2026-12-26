"""agentcore - a from-scratch AI agent stack.

* model/  : byte-level BPE tokenizer + decoder-only Transformer with BitNet b1.58 (ternary) layers
* chain/  : LangChain-style runnables, prompt templates, output parsers, memory, chat-model wrappers
* graph/  : LangGraph-style StateGraph (reducers, conditional edges, checkpoints, interrupts)
* rag/    : text splitting, embeddings, vector store and retriever
* tools/  : tool abstraction, calculator and stock-analysis tools
* agent/  : ReAct agent built on the StateGraph + synthetic training-data generator
"""

__version__ = "0.1.0"
