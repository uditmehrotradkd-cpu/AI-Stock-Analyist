import inspect
import json
from typing import Any, Callable

from ..chain.runnables import Runnable

_EMPTY = inspect.Parameter.empty


def _round_floats(value, digits=2):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {k: _round_floats(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(v, digits) for v in value]
    return value


def _coerce(value, annotation):
    if annotation in (_EMPTY, Any) or value is None:
        return value
    if annotation is bool and isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y")
    if annotation in (int, float, str):
        return annotation(value)
    return value


class Tool(Runnable):
    """Wraps a Python function so an agent can call it with JSON arguments."""

    def __init__(self, func: Callable, name: str | None = None, description: str | None = None):
        self.func = func
        self.name = name or func.__name__
        self.description = (description or inspect.getdoc(func) or "").strip()
        self.params = {
            p.name: p for p in inspect.signature(func).parameters.values()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }

    @property
    def short_description(self) -> str:
        return self.description.splitlines()[0] if self.description else ""

    def signature(self) -> str:
        parts = []
        for p in self.params.values():
            ann = getattr(p.annotation, "__name__", None) if p.annotation is not _EMPTY else None
            s = f"{p.name}: {ann}" if ann else p.name
            if p.default is not _EMPTY:
                s += f" = {p.default!r}"
            parts.append(s)
        return f"{self.name}({', '.join(parts)})"

    def _arguments(self, tool_input) -> dict:
        if isinstance(tool_input, str):
            text = tool_input.strip()
            if text.startswith("{"):
                tool_input = json.loads(text)
            else:
                required = [n for n, p in self.params.items() if p.default is _EMPTY]
                names = required or list(self.params)
                if not names:
                    return {}
                tool_input = {names[0]: text.strip("\"'")}
        if tool_input is None:
            tool_input = {}
        if not isinstance(tool_input, dict):
            raise TypeError(f"tool input must be a JSON object, got {type(tool_input).__name__}")
        unknown = set(tool_input) - set(self.params)
        if unknown:
            raise TypeError(f"unknown argument(s) {sorted(unknown)}; expected {self.signature()}")
        missing = [n for n, p in self.params.items() if p.default is _EMPTY and n not in tool_input]
        if missing:
            raise TypeError(f"missing argument(s) {missing}; expected {self.signature()}")
        return {k: _coerce(v, self.params[k].annotation) for k, v in tool_input.items()}

    def invoke(self, input, config=None):
        return self.func(**self._arguments(input))

    def run(self, tool_input) -> str:
        """Invoke and always return a string observation (errors included) for the agent."""
        try:
            result = self.invoke(tool_input)
        except Exception as e:  # the agent should see the error and recover
            result = {"error": f"{type(e).__name__}: {e}"}
        result = _round_floats(result)
        return result if isinstance(result, str) else json.dumps(result)

    def __repr__(self):
        return f"Tool({self.signature()})"


def tool(func: Callable | None = None, *, name: str | None = None, description: str | None = None):
    """Decorator: ``@tool`` or ``@tool(name="...")`` turns a function into a Tool."""
    if func is None:
        return lambda f: Tool(f, name, description)
    return Tool(func, name, description)
