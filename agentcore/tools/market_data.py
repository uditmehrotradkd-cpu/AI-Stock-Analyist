"""Local OHLCV price data. Any CSV with Date,Open,High,Low,Close,Volume columns
(e.g. exported from your broker or a data provider) can be dropped into the data folder."""

import csv
import math
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np


@dataclass
class PriceSeries:
    symbol: str
    dates: list[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self):
        return len(self.dates)


def list_symbols(data_dir) -> list[str]:
    return sorted(p.stem.upper() for p in Path(data_dir).glob("*.csv"))


def load_prices(symbol: str, data_dir) -> PriceSeries:
    symbol = symbol.strip().upper()
    path = Path(data_dir) / f"{symbol}.csv"
    if not path.exists():
        matches = [p for p in Path(data_dir).glob("*.csv") if p.stem.upper() == symbol]
        if not matches:
            available = ", ".join(list_symbols(data_dir)) or "none"
            raise FileNotFoundError(f"No price data for {symbol}. Available: {available}")
        path = matches[0]
    with path.open(newline="", encoding="utf-8") as f:
        rows = [{k.strip().lower(): v for k, v in r.items()} for r in csv.DictReader(f)]
    rows = [r for r in rows if r.get("close") not in (None, "", "null")]
    rows.sort(key=lambda r: r["date"])

    def col(name, default=0.0):
        return np.array([float(r.get(name) or default) for r in rows], dtype=np.float64)

    close = col("close")
    return PriceSeries(
        symbol=symbol,
        dates=[r["date"] for r in rows],
        open=col("open") if rows and "open" in rows[0] else close.copy(),
        high=col("high") if rows and "high" in rows[0] else close.copy(),
        low=col("low") if rows and "low" in rows[0] else close.copy(),
        close=close,
        volume=col("volume"),
    )


def generate_synthetic_prices(path, days=500, start_price=100.0, drift=0.08, volatility=0.25,
                              seed=0, start=date(2024, 1, 1)):
    """Write a synthetic geometric-Brownian-motion OHLCV series (for demos/tests only)."""
    rng = random.Random(seed)
    dt = 1 / 252
    price, d, rows = start_price, start, []
    while len(rows) < days:
        if d.weekday() < 5:
            ret = (drift - 0.5 * volatility**2) * dt + volatility * math.sqrt(dt) * rng.gauss(0, 1)
            open_ = price
            price = price * math.exp(ret)
            high = max(open_, price) * (1 + abs(rng.gauss(0, 0.004)))
            low = min(open_, price) * (1 - abs(rng.gauss(0, 0.004)))
            volume = int(rng.uniform(0.6, 1.4) * 2_000_000)
            rows.append([d.isoformat(), f"{open_:.2f}", f"{high:.2f}", f"{low:.2f}", f"{price:.2f}", volume])
        d += timedelta(days=1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
        w.writerows(rows)
