# AI Stock Analysis — StockMind (built from scratch)

An AI agent stack written from first principles. PyTorch and NumPy are used only as tensor/math
libraries — there is **no** LangChain, LangGraph, Hugging Face, or pretrained/downloaded model.

| Layer | What it is | Where |
|---|---|---|
| Tokenizer | Byte-level BPE trained on your data; one token per digit so numbers copy exactly | [agentcore/model/tokenizer.py](agentcore/model/tokenizer.py) |
| LLM | Decoder-only Transformer (RoPE, SwiGLU, RMSNorm, KV cache) | [agentcore/model/transformer.py](agentcore/model/transformer.py) |
| 1.58-bit | BitNet b1.58 `BitLinear` (ternary weights, 8-bit activations, STE) + packed 2-bit `TernaryLinear` for inference | [agentcore/model/bitlinear.py](agentcore/model/bitlinear.py) |
| Training | Pretraining + SFT with loss masking, cosine LR, checkpoints | [agentcore/model/train.py](agentcore/model/train.py) |
| "LangChain" | `Runnable` + `\|` pipes, prompt templates, parsers, memory, chat models | [agentcore/chain/](agentcore/chain) |
| "LangGraph" | `StateGraph` with reducers, conditional edges, loops, fan-out, checkpoints, interrupts | [agentcore/graph/](agentcore/graph) |
| RAG | Splitter, TF-IDF / BitNet embeddings, vector store, retriever | [agentcore/rag/](agentcore/rag) |
| Tools | `@tool` decorator, safe calculator, RSI/SMA/MACD/volatility/drawdown | [agentcore/tools/](agentcore/tools) |
| Skills | Loader/router/runner for the 75-skill **Claude Trading Skills** library (SKILL.md format) | [agentcore/skills/](agentcore/skills) |
| Agent | ReAct agent as a graph: `prepare → agent ⇄ tools → END` | [agentcore/agent/react.py](agentcore/agent/react.py) |

## Quick start

```powershell
pip install -r requirements.txt
python main.py setup                  # demo prices, RAG index, 6k synthetic agent dialogs, tokenizer
python main.py train --steps 3000     # train the BitNet model (tiny preset, ~4M params)
python main.py chat --verbose         # chat; -v shows Thought / Action / Observation
python main.py ask "Which is more volatile, ALPHA or BETA?" -v
python main.py quantize               # export packed 1.58-bit checkpoint
python -m pytest -q                   # tests
python examples/building_blocks.py    # tour of chains, RAG, graph and tools
```

`ALPHA`, `BETA`, `GAMMA` are **synthetic** demo prices. Put real daily data in `data/prices/<SYMBOL>.csv`
with columns `Date,Open,High,Low,Close,Volume`, then rerun `python main.py make-data` and retrain.

## Trading skills library

[third_party/claude-trading-skills](third_party/claude-trading-skills) vendors the MIT-licensed
[Claude Trading Skills](https://github.com/tradermonty/claude-trading-skills) by TraderMonty: 75 skills
and 14 workflows (its own `tests/` folders were left out). Each skill is a `SKILL.md` with instructions,
plus optional `references/` and `scripts/`.
[agentcore/skills](agentcore/skills) makes them part of the agent:

* **Routing:** `find_skill(query)` ranks skills with BM25 over name, description and index summary.
* **Progressive disclosure:** `read_skill(name, section)` returns a skill's description, API needs, scripts
  and one section (e.g. `Workflow`) without loading the whole file.
* **Execution:** `run_skill(name, script, args)` runs a skill script in a subprocess. Args are given as a JSON
  object (converted to `--flags`); reports go to `reports/skills/`.
* **Native tool:** `position_size(...)` calls the vendored position-sizer in-process.
* **RAG:** every SKILL.md, reference doc and workflow is chunked into a BM25 index. `search_knowledge`
  fuses it with the curated knowledge base using Reciprocal Rank Fusion.
* **Training data:** the synthetic SFT data includes `find_skill`, `read_skill` and `position_size` dialogs,
  and the skill docs are added to the tokenizer and pretraining text.

```powershell
python main.py skills list --no-api          # 46 skills that need no paid data API
python main.py skills find kelly position sizing
python main.py skills show exposure-coach
python main.py skills workflows              # e.g. market-regime-daily steps and decision gates
python main.py skills run position-sizer -- --account-size 10000 --entry 20 --stop 19 --risk-pct 1
python main.py skills run exposure-coach -- --help
```

Skills marked `API` need FMP / FINVIZ / Alpaca / web data, so set the keys described in their `SKILL.md`
before running them. To update the library, replace the folder and run `python main.py setup`, then retrain.

## How the agent works

```
START → prepare → agent ──Action──→ tools ─┐
                    ↑                       │
                    └───── Observation ─────┘
                  agent ──Final Answer──→ END
```

1. The system prompt lists tool signatures ([build_system_prompt](agentcore/agent/react.py)).
2. The model replies `Thought / Action / Action Input {json}` or `Final Answer: ...`.
3. The tool result is fed back as an `<|observation|>` message, and the loop repeats up to `max_iterations`.
4. Conversation history is kept per `thread_id` by the graph checkpointer.
5. Knowledge questions use **agentic RAG**: the model calls `search_knowledge` itself. Pass
   `retriever=` to `ReActAgent` to also prefetch context into the prompt (classic RAG).

A small model trained from zero cannot pick up tool use from general text, so
[synthetic.py](agentcore/agent/synthetic.py) produces training dialogs by running the **real** tools.
The model learns the exact tool-call format and how to answer from observations.

## BitNet b1.58 in short

* Weights: `W̃ = round(clip(W / mean|W|, -1, 1))` ∈ {-1, 0, +1}, rescaled by `mean|W|`.
* Activations: per-token absmax to int8.
* Training keeps full-precision latent weights; gradients pass through the quantizers (straight-through estimator).
* `python main.py quantize` stores each ternary weight in 2 bits (4 per byte). Embeddings and output head stay higher precision, as in the paper.

## Scaling up

* **Use your GPU.** A CPU-only PyTorch trains far slower. For the RTX 5070 (Blackwell) you need a CUDA 12.8+
  build, and the driver must support that CUDA version (`nvidia-smi`). With Python 3.14, torch 2.15.0 is published
  for CUDA 13.2:
  `pip install --force-reinstall --no-deps --no-cache-dir torch==2.15.0+cu132 --index-url https://download.pytorch.org/whl/cu132`
  Training then uses CUDA + bfloat16 automatically, and the log shows peak GPU memory.
* **Batch size vs. GPU memory.** `--batch-size` is the micro-batch that must fit in VRAM; `--grad-accum N`
  sums gradients over N micro-batches per update, so the effective batch is `batch-size × grad-accum`.
  Measured on an 8 GB RTX 5070 Laptop GPU for the small preset: `8 × 4` uses 4.0 GB at ~0.7 s/step, and
  `16 × 2` uses 7.4 GB (too close to the limit). Larger micro-batches are faster because they cut per-kernel overhead.
  ```powershell
  python main.py make-data --n 30000      # more varied dialogs so a bigger model doesn't memorize them
  python main.py train --preset small --steps 5000 --batch-size 8 --grad-accum 4 --eval-every 500
  ```
* Presets: `tiny` (4.3M params), `small` (27.8M), `base` (88.1M; needs a small micro-batch plus accumulation on 8 GB).
* More language ability: add plain-text `.txt` files to `data/corpus/` (books, filings, news you have
  rights to use). They are mixed into training as next-token prediction, and also into the tokenizer.
* New tools: write a function with `@tool`, add it in [app.py](agentcore/app.py), and add examples for it
  in `synthetic.py`. Then regenerate the data and retrain.

## Layout

```
main.py                 CLI
agentcore/model         tokenizer, BitNet transformer, training, chat template
agentcore/chain         runnables, prompts, parsers, memory, chat models
agentcore/graph         StateGraph engine + checkpointers
agentcore/rag           documents, splitter, embeddings, vector store
agentcore/tools         tool base, calculator, market data, indicators, stock tools
agentcore/agent         ReAct agent + synthetic data generator
agentcore/skills        skill registry, router, script runner, skill tools
third_party/            vendored Claude Trading Skills (MIT, see its LICENSE)
data/                   prices, knowledge base, corpus, generated SFT data
checkpoints/, stores/   trained model/tokenizer, vector + BM25 indexes (generated)
tests/                  pytest suite
```

> Educational project: outputs are not financial advice.
