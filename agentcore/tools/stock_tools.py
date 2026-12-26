import re

from . import indicators as ind
from .base import Tool, tool
from .market_data import list_symbols as _list_symbols
from .market_data import load_prices


def make_stock_tools(data_dir) -> list[Tool]:
    """Create stock-analysis tools bound to a folder of OHLCV CSV files."""

    @tool
    def list_symbols() -> dict:
        """List the stock symbols available in the local price database."""
        return {"symbols": _list_symbols(data_dir)}

    @tool
    def price_summary(symbol: str, days: int = 30) -> dict:
        """Latest close, % change, high and low over the last N trading days."""
        s = load_prices(symbol, data_dir)
        days = max(1, min(days, len(s) - 1))
        window = s.close[-(days + 1):]
        return {
            "symbol": s.symbol,
            "last_date": s.dates[-1],
            "last_close": float(s.close[-1]),
            "days": days,
            "change_pct": float((window[-1] / window[0] - 1) * 100),
            "high": float(s.high[-days:].max()),
            "low": float(s.low[-days:].min()),
        }

    @tool
    def sma(symbol: str, window: int = 20) -> dict:
        """Simple moving average of the close and whether price is above or below it."""
        s = load_prices(symbol, data_dir)
        value = float(ind.sma(s.close, window)[-1])
        close = float(s.close[-1])
        return {"symbol": s.symbol, "window": window, "sma": value, "close": close,
                "position": "above" if close >= value else "below"}

    @tool
    def rsi(symbol: str, period: int = 14) -> dict:
        """Relative Strength Index; above 70 is overbought, below 30 is oversold."""
        s = load_prices(symbol, data_dir)
        value = ind.rsi(s.close, period)
        signal = "overbought" if value > 70 else "oversold" if value < 30 else "neutral"
        return {"symbol": s.symbol, "period": period, "rsi": value, "signal": signal}

    @tool
    def macd(symbol: str) -> dict:
        """MACD (12, 26, 9) line, signal line, histogram and momentum trend."""
        s = load_prices(symbol, data_dir)
        line, sig, hist = ind.macd(s.close)
        return {"symbol": s.symbol, "macd": line, "signal": sig, "histogram": hist,
                "trend": "bullish" if hist >= 0 else "bearish"}

    @tool
    def volatility(symbol: str, window: int = 30) -> dict:
        """Annualized volatility (%) of daily returns over the last N days."""
        s = load_prices(symbol, data_dir)
        return {"symbol": s.symbol, "window": window,
                "volatility_pct": ind.annualized_volatility(s.close, window) * 100}

    @tool
    def max_drawdown(symbol: str) -> dict:
        """Largest peak-to-trough decline (%) in the price history."""
        s = load_prices(symbol, data_dir)
        dd, peak, trough = ind.max_drawdown(s.close)
        return {"symbol": s.symbol, "max_drawdown_pct": dd * 100,
                "peak_date": s.dates[peak], "trough_date": s.dates[trough]}

    return [list_symbols, price_summary, sma, rsi, macd, volatility, max_drawdown]


def _clean(text: str) -> str:
    lines = [l for l in text.splitlines() if not l.lstrip().startswith("#")]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def make_knowledge_tool(retriever, max_chars: int = 240) -> Tool:
    """Agentic RAG: expose the retriever as a tool the agent decides when to call."""

    @tool(name="search_knowledge")
    def search_knowledge(query: str) -> dict:
        """Search the knowledge base for explanations of finance and trading concepts."""
        docs = retriever.invoke(query)
        return {"results": [{"source": d.metadata.get("source", "?"), "text": _clean(d.page_content)[:max_chars]}
                            for d in docs]}

    return search_knowledge
