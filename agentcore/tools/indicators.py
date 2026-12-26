"""Technical indicators implemented with NumPy."""

import numpy as np


def _require(x, n, what):
    if len(x) < n:
        raise ValueError(f"{what} needs at least {n} data points, got {len(x)}")


def sma(x: np.ndarray, window: int) -> np.ndarray:
    _require(x, window, "SMA")
    c = np.cumsum(np.insert(np.asarray(x, dtype=np.float64), 0, 0.0))
    return (c[window:] - c[:-window]) / window


def ema(x: np.ndarray, span: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    alpha = 2.0 / (span + 1)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def rsi(close: np.ndarray, period: int = 14) -> float:
    """Wilder's Relative Strength Index of the latest bar."""
    _require(close, period + 1, "RSI")
    delta = np.diff(np.asarray(close, dtype=np.float64))
    gains, losses = np.clip(delta, 0, None), np.clip(-delta, 0, None)
    avg_gain, avg_loss = gains[:period].mean(), losses[:period].mean()
    for g, l in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    if avg_loss == 0:
        return 100.0
    return float(100 - 100 / (1 + avg_gain / avg_loss))


def macd(close: np.ndarray, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple[float, float, float]:
    _require(close, slow + signal, "MACD")
    line = ema(close, fast) - ema(close, slow)
    sig = ema(line, signal)
    return float(line[-1]), float(sig[-1]), float(line[-1] - sig[-1])


def returns(close: np.ndarray) -> np.ndarray:
    close = np.asarray(close, dtype=np.float64)
    return close[1:] / close[:-1] - 1


def annualized_volatility(close: np.ndarray, window: int | None = None) -> float:
    r = returns(close)
    if window:
        r = r[-window:]
    _require(r, 2, "volatility")
    return float(np.std(r, ddof=1) * np.sqrt(252))


def max_drawdown(close: np.ndarray) -> tuple[float, int, int]:
    """Return (drawdown as a negative fraction, peak index, trough index)."""
    close = np.asarray(close, dtype=np.float64)
    peaks = np.maximum.accumulate(close)
    dd = close / peaks - 1
    trough = int(np.argmin(dd))
    peak = int(np.argmax(close[: trough + 1]))
    return float(dd[trough]), peak, trough
