"""StockMind command line.

    python main.py setup                 # sample prices, RAG index, synthetic agent data, tokenizer
    python main.py train --preset tiny   # train the BitNet b1.58 transformer
    python main.py chat --verbose        # talk to the agent
    python main.py ask "What is the RSI of ALPHA?"
    python main.py quantize              # pack weights to 2-bit ternary for inference
"""

import argparse
import json
import sys
from pathlib import Path

from agentcore.app import Paths, build_agent, build_store, build_tools, load_skills


def cmd_prices(args, paths: Paths):
    from agentcore.tools import generate_synthetic_prices

    specs = {"ALPHA": (120.0, 0.12, 0.22, 1), "BETA": (45.0, 0.02, 0.38, 2), "GAMMA": (300.0, 0.08, 0.15, 3)}
    for sym, (price, drift, vol, seed) in specs.items():
        path = paths.prices / f"{sym}.csv"
        if path.exists() and not args.force:
            print(f"keep  {path}")
            continue
        generate_synthetic_prices(path, days=500, start_price=price, drift=drift, volatility=vol, seed=seed)
        print(f"wrote {path} (synthetic demo data)")


def cmd_ingest(args, paths: Paths):
    store = build_store(paths, args.chunk_size, args.chunk_overlap)
    print(f"indexed {len(store)} chunks from {paths.knowledge} -> {paths.store}")


def cmd_make_data(args, paths: Paths):
    from agentcore.agent import generate_agent_dataset

    registry = load_skills(paths.skills_root)
    names = [s.id for s in registry.skills.values()] if registry else []
    data = generate_agent_dataset(build_tools(paths), n=args.n, seed=args.seed, skill_names=names)
    paths.sft.parent.mkdir(parents=True, exist_ok=True)
    with paths.sft.open("w", encoding="utf-8") as f:
        for ex in data:
            f.write(json.dumps(ex) + "\n")
    print(f"wrote {len(data)} agent conversations -> {paths.sft}")


def _corpus_files(paths: Paths):
    files = sorted(paths.knowledge.glob("*.md")) + sorted(paths.corpus.glob("*.txt"))
    skills_dir = paths.skills_root / "skills"
    if skills_dir.is_dir():
        files += sorted(skills_dir.glob("*/SKILL.md")) + sorted(skills_dir.glob("*/references/**/*.md"))
    return [f for f in files if f.stat().st_size > 0]


def cmd_tokenizer(args, paths: Paths):
    from agentcore.model import BPETokenizer
    from agentcore.model.chat_format import render_chat

    parts = [f.read_text(encoding="utf-8", errors="replace") for f in _corpus_files(paths)]
    if paths.sft.exists():
        with paths.sft.open(encoding="utf-8") as f:
            parts += [render_chat(json.loads(line)["messages"], False) for line in f if line.strip()]
    text = "\n".join(parts)
    print(f"training BPE on {len(text) / 1e6:.2f}M characters, vocab_size={args.vocab_size} ...")
    tok = BPETokenizer.train(text, args.vocab_size, verbose=True)
    tok.save(paths.tokenizer)
    sample = "What is the RSI of ALPHA?"
    print(f"saved {paths.tokenizer} (vocab {tok.vocab_size}); {sample!r} -> {len(tok.encode(sample))} tokens")


def cmd_setup(args, paths: Paths):
    cmd_prices(args, paths)
    cmd_ingest(args, paths)
    cmd_make_data(args, paths)
    cmd_tokenizer(args, paths)


def cmd_train(args, paths: Paths):
    from agentcore.model import PRESETS, BPETokenizer, ModelConfig
    from agentcore.model.train import TrainConfig, train

    tok = BPETokenizer.load(paths.tokenizer)
    cfg = ModelConfig(**PRESETS[args.preset], bitnet=not args.no_bitnet)
    tcfg = TrainConfig(steps=args.steps, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
                       device=args.device, out=str(args.out or paths.model), eval_every=args.eval_every)
    text_files = _corpus_files(paths)
    sft_files = [paths.sft] if paths.sft.exists() else []
    train(cfg, tok, text_files, sft_files, tcfg, init_checkpoint=args.resume)


def cmd_quantize(args, paths: Paths):
    from agentcore.model.train import export_ternary

    src = Path(args.ckpt or paths.model)
    dst = Path(args.out or src.with_name(src.stem + "_ternary.pt"))
    s = export_ternary(src, dst)
    print(f"{src.name}: {s['src_bytes'] / 1e6:.2f} MB -> {dst.name}: {s['dst_bytes'] / 1e6:.2f} MB")
    print(f"{s['ternary_params'] / 1e6:.2f}M of {s['total_params'] / 1e6:.2f}M params stored as 2-bit ternary")


def _load_agent(args, paths: Paths):
    from agentcore.chain import BitNetChatModel

    ckpt = Path(args.ckpt or paths.model)
    if not ckpt.exists():
        sys.exit(f"no model at {ckpt}; run `python main.py setup` and `python main.py train` first")
    llm = BitNetChatModel.from_checkpoint(ckpt, device=args.device, temperature=args.temperature,
                                          max_new_tokens=args.max_new_tokens)
    return build_agent(llm, paths, max_iterations=args.max_iterations)


def _run_turn(agent, text, verbose, thread="cli") -> str:
    answer = ""
    for event in agent.stream(text, thread_id=thread):
        for node, update in event.items():
            if not update:
                continue
            if node == "agent" and update.get("action") is not None and verbose:
                print(f"  \033[90m{update['scratchpad'][-1].content}\033[0m")
            elif node == "tools" and verbose:
                print(f"  \033[36mObservation: {update['scratchpad'][-1].content}\033[0m")
            elif node == "agent" and update.get("messages"):
                answer = update["messages"][-1].content
    return answer


def cmd_chat(args, paths: Paths):
    agent = _load_agent(args, paths)
    print("StockMind ready. Commands: /reset, /graph, /quit")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text == "/reset":
            agent.reset("cli")
            print("conversation cleared")
            continue
        if text == "/graph":
            print(agent.graph.draw_mermaid())
            continue
        print(f"bot> {_run_turn(agent, text, args.verbose)}")


def cmd_ask(args, paths: Paths):
    agent = _load_agent(args, paths)
    print(_run_turn(agent, args.question, args.verbose))


def cmd_graph(args, paths: Paths):
    from agentcore.chain import ScriptedChatModel

    print(build_agent(ScriptedChatModel(["Final Answer: -"]), paths).graph.draw_mermaid())


def cmd_skills(args, paths: Paths):
    from agentcore.skills import run_skill_script

    registry = load_skills(paths.skills_root)
    if registry is None:
        sys.exit(f"no skills found under {paths.skills_root}")
    if args.action == "list":
        no_api = args.no_api or "--no-api" in args.rest
        for cat in registry.categories:
            skills = [s for s in registry.list(cat, no_api=no_api)]
            if not skills:
                continue
            print(f"\n[{cat}]")
            for s in skills:
                flag = "API " if s.needs_api else "    "
                print(f"  {flag}{s.id:38s} {s.short_description[:90]}")
        print(f"\n{len(registry)} skills; 'API' = needs an external data/broker integration")
    elif args.action == "find":
        for s, score in registry.find(" ".join(args.rest), k=5):
            print(f"{score:6.2f}  {s.id:36s} {s.short_description[:90]}")
    elif args.action == "show":
        s = registry.get(" ".join(args.rest))
        print(f"{s.display_name} ({s.id}) [{s.category}, {s.status}]\n{s.description}\n")
        print("Needs:", "; ".join(s.requirements) or "no external API")
        print("Scripts:", ", ".join(p.name for p in s.scripts) or "none (instructions only)")
        print("References:", ", ".join(p.name for p in s.references) or "none")
        print("Sections:", " | ".join(s.headings()[:15]))
        print(f"Path: {s.path}")
    elif args.action == "workflows":
        for wf in registry.workflows.values():
            print(wf.describe(), end="\n\n")
    elif args.action == "run":
        if not args.rest:
            sys.exit("usage: python main.py skills run <skill> [--script NAME] [--] <script args>")
        extra, script = args.rest[1:], args.script
        if extra[:1] == ["--script"] and len(extra) > 1:
            script, extra = extra[1], extra[2:]
        if extra[:1] == ["--"]:
            extra = extra[1:]
        result = run_skill_script(registry.get(args.rest[0]), script, extra,
                                  output_dir=paths.reports / "skills", timeout=args.timeout, max_chars=20000)
        print(result.get("stdout", ""), result.get("stderr", ""), result.get("error", ""), sep="\n")
        sys.exit(result.get("returncode", 1))


def main(argv=None):
    p = argparse.ArgumentParser(description="StockMind: from-scratch BitNet agent")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_)
        sp.set_defaults(fn=fn)
        return sp

    for name, fn, help_ in [("prices", cmd_prices, "generate synthetic demo price CSVs"),
                            ("setup", cmd_setup, "prices + ingest + make-data + tokenizer")]:
        sp = add(name, fn, help_)
        sp.add_argument("--force", action="store_true", help="overwrite existing price files")
        if name == "setup":
            sp.add_argument("--n", type=int, default=6000)
            sp.add_argument("--seed", type=int, default=0)
            sp.add_argument("--vocab-size", type=int, default=4096)
            sp.add_argument("--chunk-size", type=int, default=400)
            sp.add_argument("--chunk-overlap", type=int, default=60)

    sp = add("ingest", cmd_ingest, "build the RAG vector store from data/knowledge")
    sp.add_argument("--chunk-size", type=int, default=400)
    sp.add_argument("--chunk-overlap", type=int, default=60)

    sp = add("make-data", cmd_make_data, "generate synthetic agent SFT conversations")
    sp.add_argument("--n", type=int, default=6000)
    sp.add_argument("--seed", type=int, default=0)

    sp = add("tokenizer", cmd_tokenizer, "train the BPE tokenizer")
    sp.add_argument("--vocab-size", type=int, default=4096)

    sp = add("train", cmd_train, "train the transformer")
    sp.add_argument("--preset", choices=["tiny", "small", "base"], default="tiny")
    sp.add_argument("--steps", type=int, default=3000)
    sp.add_argument("--batch-size", type=int, default=16, help="sequences per micro-batch (bounded by GPU memory)")
    sp.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    sp.add_argument("--lr", type=float, default=2e-3)
    sp.add_argument("--eval-every", type=int, default=250)
    sp.add_argument("--device", default=None)
    sp.add_argument("--out", default=None)
    sp.add_argument("--resume", default=None, help="continue training from a checkpoint")
    sp.add_argument("--no-bitnet", action="store_true", help="use full-precision linear layers instead")

    sp = add("quantize", cmd_quantize, "export packed 1.58-bit ternary checkpoint")
    sp.add_argument("--ckpt", default=None)
    sp.add_argument("--out", default=None)

    for name, fn in [("chat", cmd_chat), ("ask", cmd_ask)]:
        sp = add(name, fn, "interactive chat" if name == "chat" else "ask one question")
        if name == "ask":
            sp.add_argument("question")
        sp.add_argument("--ckpt", default=None)
        sp.add_argument("--device", default=None)
        sp.add_argument("--temperature", type=float, default=0.0)
        sp.add_argument("--max-new-tokens", type=int, default=160)
        sp.add_argument("--max-iterations", type=int, default=4)
        sp.add_argument("--verbose", "-v", action="store_true", help="show thoughts, actions and observations")

    add("graph", cmd_graph, "print the agent graph as Mermaid")

    sp = add("skills", cmd_skills, "browse / search / run the trading skills library")
    sp.add_argument("action", choices=["list", "find", "show", "workflows", "run"])
    sp.add_argument("rest", nargs=argparse.REMAINDER, help="query, skill name, or: <skill> <script args...>")
    sp.add_argument("--no-api", action="store_true", help="list only skills that need no external API")
    sp.add_argument("--script", default=None, help="script to run when a skill has several")
    sp.add_argument("--timeout", type=int, default=300)

    args = p.parse_args(argv)
    args.fn(args, Paths())


if __name__ == "__main__":
    main()
