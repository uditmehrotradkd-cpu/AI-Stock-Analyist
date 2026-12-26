"""Synthetic supervised data that teaches a small from-scratch model to act as a ReAct
agent: pick a tool, emit JSON arguments, then answer from the observation.

Observations come from running the *real* tools, so the model learns the exact formats
it will see at inference time.
"""

import json
import random

from .react import build_system_prompt

KNOWLEDGE_TOPICS = [
    "RSI", "the relative strength index", "MACD", "a moving average", "a simple moving average",
    "an exponential moving average", "volatility", "max drawdown", "drawdown", "the P/E ratio",
    "price to earnings ratio", "diversification", "Bollinger Bands", "support and resistance",
    "dollar cost averaging", "a stop loss", "market capitalization", "dividend yield", "beta",
    "a bull market", "a bear market", "candlestick charts", "risk management", "position sizing",
]
FAKE_SYMBOLS = ["TSLA", "AAPL", "MSFT", "NVDA", "AMZN", "GOOG", "META", "XYZ", "QQQ", "SPY"]
SKILL_INTENTS = [
    "position sizing", "backtesting a strategy", "market breadth", "dividend stocks", "journaling my trades",
    "options strategies", "spotting a market top", "planning exits", "earnings trades", "sector rotation",
    "VCP setups", "pair trading", "the macro regime", "a market bubble", "reviewing my trade performance",
    "a daily market check", "breakout trade plans", "a drawdown circuit breaker", "futures position sizing",
    "undervalued growth stocks", "institutional flow", "economic calendar events", "a weekly portfolio review",
    "checking data quality", "CANSLIM screening", "news reactions", "theme detection", "pre-trade discipline",
]


def _num(v) -> str:
    return json.dumps(v)


def _action(thought: str, tool: str, args: dict) -> str:
    return f"Thought: {thought}\nAction: {tool}\nAction Input: {json.dumps(args)}"


def _final(text: str) -> str:
    return f"Final Answer: {text}"


SIGNAL_TEXT = {
    "overbought": "overbought (above 70)",
    "oversold": "oversold (below 30)",
    "neutral": "neutral (between 30 and 70)",
}


class _Gen:
    def __init__(self, tools: dict, rng: random.Random, skill_names=()):
        self.tools = tools
        self.rng = rng
        self.skill_names = list(skill_names)
        self.symbols = json.loads(tools["list_symbols"].run({}))["symbols"]
        if not self.symbols:
            raise ValueError("no price data found; generate or add CSV files first")
        self.unknown = [s for s in FAKE_SYMBOLS if s not in self.symbols]

    def call(self, tool: str, args: dict):
        obs = self.tools[tool].run(args)
        return obs, json.loads(obs)

    def sym(self):
        s = self.rng.choice(self.symbols)
        return s, self.rng.choice([s, s, s.lower(), s.title()])

    def single(self, thought, tool, args, answer_fn):
        obs, data = self.call(tool, args)
        if "error" in data:
            return None
        return [("assistant", _action(thought, tool, args)), ("observation", obs), ("assistant", _final(answer_fn(data)))]

    def rsi(self):
        s, shown = self.sym()
        p = self.rng.choice([7, 10, 14, 14, 14, 21])
        templates = (["What is the {p}-day RSI of {s}?", "Calculate RSI({p}) for {s}.", "RSI {p} for {s}"]
                     if p != 14 else
                     ["What is the RSI of {s}?", "Is {s} overbought?", "Is {s} oversold right now?",
                      "Give me the RSI of {s}", "rsi {s}", "Check the momentum of {s} with RSI.",
                      "What is the 14-day RSI of {s}?"])
        q = self.rng.choice(templates).format(s=shown, p=p)
        args = {"symbol": s} if p == 14 else {"symbol": s, "period": p}
        return q, self.single(f"I need the RSI of {s}.", "rsi", args,
                              lambda d: f"The {d['period']}-day RSI of {d['symbol']} is {_num(d['rsi'])}, "
                                        f"which is {SIGNAL_TEXT[d['signal']]}.")

    def sma(self):
        s, shown = self.sym()
        w = self.rng.choice([10, 20, 20, 50, 50, 100, 200])
        q = self.rng.choice([
            "What is the {w}-day moving average of {s}?", "SMA {w} for {s}", "Show the {w}-day SMA of {s}.",
            "Is {s} trading above its {w}-day average?", "Calculate the {w} day simple moving average for {s}",
        ]).format(s=shown, w=w)
        return q, self.single(f"I need the {w}-day SMA of {s}.", "sma", {"symbol": s, "window": w},
                              lambda d: f"The {d['window']}-day SMA of {d['symbol']} is {_num(d['sma'])}. "
                                        f"The last close of {_num(d['close'])} is {d['position']} the average.")

    def macd(self):
        s, shown = self.sym()
        q = self.rng.choice([
            "What does MACD say about {s}?", "Show MACD for {s}", "Is the momentum of {s} bullish or bearish?",
            "MACD of {s}?", "Give me the MACD signal for {s}.",
        ]).format(s=shown)
        return q, self.single(f"I need the MACD of {s}.", "macd", {"symbol": s},
                              lambda d: f"For {d['symbol']}, MACD is {_num(d['macd'])} vs signal {_num(d['signal'])} "
                                        f"(histogram {_num(d['histogram'])}), so momentum is {d['trend']}.")

    def volatility(self):
        s, shown = self.sym()
        w = self.rng.choice([20, 30, 30, 60, 90])
        if w == 30 and self.rng.random() < 0.5:
            q = self.rng.choice(["How volatile is {s}?", "How risky is {s}?", "Volatility of {s}"]).format(s=shown)
            args = {"symbol": s}
        else:
            q = self.rng.choice(["What is the {w}-day volatility of {s}?", "Annualized volatility of {s} over {w} days",
                                 "How volatile was {s} in the last {w} days?"]).format(s=shown, w=w)
            args = {"symbol": s, "window": w}
        return q, self.single(f"I need the volatility of {s}.", "volatility", args,
                              lambda d: f"The annualized volatility of {d['symbol']} over the last {d['window']} "
                                        f"days is {_num(d['volatility_pct'])}%.")

    def drawdown(self):
        s, shown = self.sym()
        q = self.rng.choice(["What is the max drawdown of {s}?", "How much did {s} fall from its peak?",
                             "Worst drawdown for {s}", "Maximum drawdown of {s}?"]).format(s=shown)
        return q, self.single(f"I need the maximum drawdown of {s}.", "max_drawdown", {"symbol": s},
                              lambda d: f"The maximum drawdown of {d['symbol']} was {_num(d['max_drawdown_pct'])}% "
                                        f"(peak on {d['peak_date']}, trough on {d['trough_date']}).")

    def summary(self):
        s, shown = self.sym()
        days = self.rng.choice([5, 10, 30, 30, 60, 90])
        if days == 30 and self.rng.random() < 0.5:
            q = self.rng.choice(["How is {s} doing?", "What is the latest price of {s}?", "Summarize {s}",
                                 "Price of {s}?"]).format(s=shown)
            args = {"symbol": s}
        else:
            q = self.rng.choice(["Give me a summary of {s} over the last {d} days", "How did {s} perform in the last {d} days?",
                                 "{s} performance over {d} days"]).format(s=shown, d=days)
            args = {"symbol": s, "days": days}
        return q, self.single(f"I need a price summary of {s}.", "price_summary", args,
                              lambda d: f"{d['symbol']} last closed at {_num(d['last_close'])} on {d['last_date']}. "
                                        f"Over the last {d['days']} days it changed {_num(d['change_pct'])}% "
                                        f"(high {_num(d['high'])}, low {_num(d['low'])}).")

    def list_symbols(self):
        q = self.rng.choice(["Which stocks can you analyze?", "List available symbols", "What tickers do you have data for?",
                             "Which symbols are available?"])
        return q, self.single("I should list the available symbols.", "list_symbols", {},
                              lambda d: f"I have price data for: {', '.join(d['symbols'])}.")

    def unknown_symbol(self):
        if not self.unknown:
            return self.rsi()
        bad = self.rng.choice(self.unknown)
        tool, q = self.rng.choice([("rsi", "What is the RSI of {s}?"), ("price_summary", "How is {s} doing?"),
                                   ("volatility", "How volatile is {s}?"), ("macd", "Show MACD for {s}")])
        q = q.format(s=bad)
        obs, data = self.call(tool, {"symbol": bad})
        avail = ", ".join(self.symbols)
        return q, [("assistant", _action(f"I need data for {bad}.", tool, {"symbol": bad})), ("observation", obs),
                   ("assistant", _final(f"I don't have price data for {bad}. Available symbols: {avail}."))]

    def compare(self):
        if len(self.symbols) < 2:
            return self.volatility()
        a, b = self.rng.sample(self.symbols, 2)
        if self.rng.random() < 0.5:
            q = self.rng.choice(["Which is more volatile, {a} or {b}?", "Compare the volatility of {a} and {b}."]).format(a=a, b=b)
            tool, key, args = "volatility", "volatility_pct", {}
        else:
            q = self.rng.choice(["Which performed better over the last 30 days, {a} or {b}?",
                                 "Compare the 30-day performance of {a} and {b}."]).format(a=a, b=b)
            tool, key, args = "price_summary", "change_pct", {}
        obs_a, da = self.call(tool, {"symbol": a, **args})
        obs_b, db = self.call(tool, {"symbol": b, **args})
        (wn, wv), (ln, lv) = sorted([(a, da[key]), (b, db[key])], key=lambda x: -x[1])
        verdict = "is more volatile" if tool == "volatility" else "performed better over the last 30 days"
        return q, [
            ("assistant", _action(f"I need the {tool.replace('_', ' ')} of {a} first.", tool, {"symbol": a})),
            ("observation", obs_a),
            ("assistant", _action(f"Now I need the {tool.replace('_', ' ')} of {b}.", tool, {"symbol": b})),
            ("observation", obs_b),
            ("assistant", _final(f"{wn} {verdict} ({_num(wv)}% vs {_num(lv)}% for {ln}).")),
        ]

    def knowledge(self):
        if "search_knowledge" not in self.tools:
            return self.rsi()
        topic = self.rng.choice(KNOWLEDGE_TOPICS)
        q = self.rng.choice(["What is {t}?", "Explain {t}.", "What does {t} mean?", "Can you tell me about {t}?",
                             "How does {t} work?", "Define {t}"]).format(t=topic)
        query = topic.removeprefix("the ").removeprefix("a ").removeprefix("an ")
        obs, data = self.call("search_knowledge", {"query": query})
        results = data.get("results") or []
        if results:
            text = results[0]["text"]
            first = text.split(". ")[0].rstrip(".") + "."
            answer = f"{first} (source: {results[0]['source']})"
        else:
            answer = "I could not find that in my knowledge base."
        return q, [("assistant", _action(f"I should search the knowledge base for {query}.", "search_knowledge",
                                         {"query": query})),
                   ("observation", obs), ("assistant", _final(answer))]

    def calculator(self):
        r = self.rng
        a = r.choice([r.randint(2, 999), r.randint(1000, 99999), round(r.uniform(1, 500), 2)])
        b = r.choice([r.randint(2, 99), r.randint(2, 99), r.randint(100, 999)])
        kind = r.randrange(5)
        if kind == 0:
            q = r.choice(["What is {a} times {b}?", "{a} * {b}", "Multiply {a} by {b}."]).format(a=a, b=b)
            expr, lead = f"{a}*{b}", "The result is"
        elif kind == 1:
            q = r.choice(["What is {a} plus {b}?", "{a} + {b}", "Add {a} and {b}."]).format(a=a, b=b)
            expr, lead = f"{a}+{b}", "The result is"
        elif kind == 2:
            b = r.randint(1, 99)
            q = r.choice(["What is {b}% of {a}?", "{b} percent of {a}", "Calculate {b}% of {a}."]).format(a=a, b=b)
            expr, lead = f"{b}/100*{a}", "The result is"
        elif kind == 3:
            q = r.choice(["If I buy {b} shares at {a}, how much do I pay?",
                          "Cost of {b} shares at {a} each?"]).format(a=a, b=b)
            expr, lead = f"{b}*{a}", "The total cost is"
        else:
            new = round(a * r.uniform(0.7, 1.4), 2)
            q = r.choice(["What is the percent change from {a} to {n}?",
                          "Price went from {a} to {n}. What is the % change?"]).format(a=a, n=new)
            expr, lead = f"({new}-{a})/{a}*100", "The percent change is"
        obs, data = self.call("calculator", {"expression": expr})
        return q, [("assistant", _action("I should calculate this.", "calculator", {"expression": expr})),
                   ("observation", obs), ("assistant", _final(f"{lead} {_num(data['result'])}."))]

    def advice(self):
        s, shown = self.sym()
        q = self.rng.choice(["Should I buy {s}?", "Is {s} a good investment?", "Should I sell {s}?"]).format(s=shown)
        return q, self.single(f"I can check the RSI of {s} for context.", "rsi", {"symbol": s},
                              lambda d: f"I can't give financial advice, but {d['symbol']} has an RSI of {_num(d['rsi'])} "
                                        f"({d['signal']}). Consider your goals and risk tolerance.")

    def find_skill(self):
        if "find_skill" not in self.tools:
            return self.rsi()
        intent = self.rng.choice(SKILL_INTENTS + self.skill_names)
        q = self.rng.choice(["Which skill should I use for {i}?", "Is there a skill for {i}?", "Help me with {i}.",
                             "What tool helps with {i}?", "I need help with {i}"]).format(i=intent)
        obs, data = self.call("find_skill", {"query": intent})
        if not data.get("skills"):
            return None, None
        best = data["skills"][0]
        api = "It needs an external data API." if best["needs_api"] else "It needs no API key."
        return q, [("assistant", _action(f"I should find a skill for {intent}.", "find_skill", {"query": intent})),
                   ("observation", obs),
                   ("assistant", _final(f"Use the {best['name']} skill: {best['about']} {api}"))]

    def read_skill(self):
        if "read_skill" not in self.tools or not self.skill_names:
            return self.rsi()
        name = self.rng.choice(self.skill_names).replace(" ", "-")
        shown = self.rng.choice([name, name.replace("-", " ")])
        q = self.rng.choice(["How do I use the {s} skill?", "What does the {s} skill do?",
                             "Tell me about the {s} skill.", "Explain {s}"]).format(s=shown)
        obs, data = self.call("read_skill", {"name": name})
        if "error" in data:
            return None, None
        api = "It needs an external data API." if data["needs_api"] else "It needs no API key."
        script = f" Main script: {data['scripts'][0]}." if data["scripts"] else ""
        return q, [("assistant", _action(f"I should read the {name} skill.", "read_skill", {"name": name})),
                   ("observation", obs), ("assistant", _final(f"{data['description']} {api}{script}"))]

    def position_size(self):
        if "position_size" not in self.tools:
            return self.calculator()
        r = self.rng
        # wide, varied values (round and decimal) force the model to copy numbers from the question
        acct = r.choice([r.randint(1, 500) * 1000, r.randint(2, 100) * 500, r.randint(1000, 500000)])
        if r.random() < 0.4:
            entry = r.randint(5, 600)
            stop = r.randint(max(1, int(entry * 0.85)), entry - 1)
        else:
            entry = round(r.uniform(5, 600), 2)
            stop = round(entry * (1 - r.uniform(0.01, 0.15)), 2)
        risk = r.choice([0.25, 0.5, 0.75, 1.0, 1.0, 1.0, 1.5, 2.0, 3.0])
        if risk == 1.0 and r.random() < 0.5:
            q = r.choice(["My account is {a}. I want to buy at {e} with a stop at {s}. How many shares?",
                          "How many shares should I buy? Account {a}, entry {e}, stop {s}.",
                          "Position size for a {a} account, entry {e}, stop loss {s}"]).format(a=acct, e=entry, s=stop)
            args = {"account_size": acct, "entry": entry, "stop": stop}
        else:
            q = r.choice(["Account {a}, entry {e}, stop {s}, risk {k}%. How many shares?",
                          "I risk {k}% of {a}. Entry {e}, stop {s}. What position size?"]).format(
                a=acct, e=entry, s=stop, k=risk)
            args = {"account_size": acct, "entry": entry, "stop": stop, "risk_pct": risk}
        obs, d = self.call("position_size", args)
        if "error" in d:
            return None, None
        return q, [("assistant", _action("I should size the position with the position sizer.", "position_size", args)),
                   ("observation", obs),
                   ("assistant", _final(f"Buy {d['shares']} shares (position {_num(d['position_value'])}), risking "
                                        f"{_num(d['risk_dollars'])} ({_num(d['risk_pct'])}% of the account) at "
                                        f"{_num(d['risk_per_share'])} per share."))]

    def smalltalk(self):
        names = ", ".join(t for t in self.tools)
        options = [
            (["hi", "hello", "hey", "Hello!", "good morning"],
             "Hello! I'm StockMind. Ask me about RSI, SMA, MACD, volatility, position sizing, trading skills or finance concepts."),
            (["who are you?", "what are you?", "introduce yourself"],
             "I'm StockMind, an AI stock analysis agent built from scratch with a 1.58-bit BitNet transformer."),
            (["what can you do?", "help", "what tools do you have?"], f"I can use these tools: {names}."),
            (["thanks", "thank you", "great, thanks!"], "You're welcome! Anything else you want to analyze?"),
        ]
        qs, answer = self.rng.choice(options)
        return self.rng.choice(qs), [("assistant", _final(answer))]


WEIGHTS = {
    "rsi": 12, "sma": 10, "macd": 8, "volatility": 8, "drawdown": 6, "summary": 10, "list_symbols": 3,
    "unknown_symbol": 4, "compare": 8, "knowledge": 15, "calculator": 8, "advice": 3, "smalltalk": 5,
    "find_skill": 10, "read_skill": 6, "position_size": 8,
}


def generate_agent_dataset(tools, n: int = 5000, seed: int = 0, history_prob: float = 0.2,
                           skill_names=()) -> list[dict]:
    rng = random.Random(seed)
    tool_map = {t.name: t for t in tools}
    gen = _Gen(tool_map, rng, skill_names)
    system_prompt = build_system_prompt(tools)
    kinds, weights = zip(*WEIGHTS.items())

    def sample():
        while True:
            q, steps = getattr(gen, rng.choices(kinds, weights)[0])()
            if steps:
                return q, steps

    data = []
    for _ in range(n):
        messages = [{"role": "system", "content": system_prompt}]
        if rng.random() < history_prob:
            prev_q, prev_steps = sample()
            prev_answer = prev_steps[-1][1].removeprefix("Final Answer: ")
            messages += [{"role": "user", "content": prev_q},
                         {"role": "assistant", "content": prev_answer, "train": False}]
        q, steps = sample()
        messages.append({"role": "user", "content": q})
        messages += [{"role": role, "content": content} for role, content in steps]
        data.append({"messages": messages})
    return data
