"""Composable runnables: ``prompt | llm | parser`` pipelines, LangChain-style."""

from typing import Any, Callable, Iterator


class Runnable:
    def invoke(self, input: Any, config: dict | None = None) -> Any:
        raise NotImplementedError

    def batch(self, inputs: list, config: dict | None = None) -> list:
        return [self.invoke(i, config) for i in inputs]

    def stream(self, input: Any, config: dict | None = None) -> Iterator[Any]:
        yield self.invoke(input, config)

    def __or__(self, other) -> "RunnableSequence":
        return RunnableSequence(self, coerce_runnable(other))

    def __ror__(self, other) -> "RunnableSequence":
        return RunnableSequence(coerce_runnable(other), self)


def coerce_runnable(obj) -> Runnable:
    if isinstance(obj, Runnable):
        return obj
    if isinstance(obj, dict):
        return RunnableParallel(obj)
    if callable(obj):
        return RunnableLambda(obj)
    raise TypeError(f"cannot convert {type(obj).__name__} to a Runnable")


class RunnableLambda(Runnable):
    def __init__(self, fn: Callable[[Any], Any]):
        self.fn = fn

    def invoke(self, input, config=None):
        return self.fn(input)

    def __repr__(self):
        return f"RunnableLambda({getattr(self.fn, '__name__', 'fn')})"


class RunnableSequence(Runnable):
    def __init__(self, *steps):
        self.steps: list[Runnable] = []
        for s in steps:
            s = coerce_runnable(s)
            self.steps.extend(s.steps if isinstance(s, RunnableSequence) else [s])

    def invoke(self, input, config=None):
        for step in self.steps:
            input = step.invoke(input, config)
        return input

    def stream(self, input, config=None):
        for step in self.steps[:-1]:
            input = step.invoke(input, config)
        yield from self.steps[-1].stream(input, config)

    def __repr__(self):
        return " | ".join(repr(s) for s in self.steps)


class RunnableParallel(Runnable):
    """Run several runnables on the same input and return a dict of their outputs."""

    def __init__(self, steps: dict | None = None, **kwargs):
        self.steps = {k: coerce_runnable(v) for k, v in {**(steps or {}), **kwargs}.items()}

    def invoke(self, input, config=None):
        return {k: r.invoke(input, config) for k, r in self.steps.items()}


class RunnablePassthrough(Runnable):
    def invoke(self, input, config=None):
        return input

    @staticmethod
    def assign(**kwargs) -> "RunnableAssign":
        return RunnableAssign(kwargs)


class RunnableAssign(Runnable):
    """Pass a dict through, adding keys computed from it."""

    def __init__(self, mapping: dict):
        self.mapping = {k: coerce_runnable(v) for k, v in mapping.items()}

    def invoke(self, input, config=None):
        return {**input, **{k: r.invoke(input, config) for k, r in self.mapping.items()}}
