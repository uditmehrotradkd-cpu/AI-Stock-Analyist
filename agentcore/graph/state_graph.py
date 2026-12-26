"""A LangGraph-style state machine.

* State is a dict described by a TypedDict. Fields annotated with a reducer, e.g.
  ``messages: Annotated[list, add_messages]``, are merged with that reducer; other
  fields are overwritten by node updates.
* Nodes are functions ``fn(state) -> dict`` (or ``fn(state, config)``) or Runnables.
* Execution proceeds in super-steps: all triggered nodes run on the same state
  snapshot, then their updates are applied and outgoing edges are followed.
* Optional checkpointer + ``thread_id`` gives persistent multi-turn state, and
  ``interrupt_before`` / ``interrupt_after`` pause the run for human review.
"""

import copy
import inspect
from typing import Annotated, Any, Callable, Iterator, get_args, get_origin, get_type_hints

from ..chain.runnables import Runnable

START = "__start__"
END = "__end__"


class GraphRecursionError(RuntimeError):
    pass


def add_messages(left: list | None, right) -> list:
    """Reducer that appends new message(s) to the existing list."""
    left = list(left or [])
    if right is None:
        return left
    return left + (list(right) if isinstance(right, (list, tuple)) else [right])


def _call_node(fn, state, config):
    if isinstance(fn, Runnable):
        return fn.invoke(state, config)
    try:
        n_params = len(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        n_params = 1
    return fn(state, config) if n_params >= 2 else fn(state)


class StateGraph:
    def __init__(self, state_schema: type | None = None):
        self.state_schema = state_schema
        self.reducers: dict[str, Callable] = {}
        self.list_fields: set[str] = set()
        if state_schema is not None:
            for name, hint in get_type_hints(state_schema, include_extras=True).items():
                base = hint
                if get_origin(hint) is Annotated:
                    base, *meta = get_args(hint)
                    reducers = [m for m in meta if callable(m)]
                    if reducers:
                        self.reducers[name] = reducers[0]
                if base is list or get_origin(base) is list:
                    self.list_fields.add(name)
        self.nodes: dict[str, Any] = {}
        self.edges: dict[str, list[str]] = {}
        self.branches: dict[str, tuple[Callable, dict | None]] = {}

    def add_node(self, name: str, fn) -> "StateGraph":
        if name in (START, END) or name in self.nodes:
            raise ValueError(f"invalid or duplicate node name {name!r}")
        self.nodes[name] = fn
        return self

    def add_edge(self, source: str, target: str) -> "StateGraph":
        self.edges.setdefault(source, []).append(target)
        return self

    def add_conditional_edges(self, source: str, router: Callable, path_map: dict | list | None = None):
        """``router(state)`` returns a key (or list of keys); ``path_map`` maps keys to nodes."""
        if isinstance(path_map, list):
            path_map = {p: p for p in path_map}
        self.branches[source] = (router, path_map)
        return self

    def set_entry_point(self, name: str) -> "StateGraph":
        return self.add_edge(START, name)

    def set_finish_point(self, name: str) -> "StateGraph":
        return self.add_edge(name, END)

    def compile(self, checkpointer=None, interrupt_before=(), interrupt_after=(), recursion_limit=25):
        if START not in self.edges and START not in self.branches:
            raise ValueError("graph has no entry point; call add_edge(START, node)")
        known = set(self.nodes) | {START, END}
        for src, targets in self.edges.items():
            for t in [src, *targets]:
                if t not in known:
                    raise ValueError(f"edge references unknown node {t!r}")
        for src, (_, path_map) in self.branches.items():
            targets = list(path_map.values()) if path_map else []
            for t in [src, *targets]:
                if t not in known:
                    raise ValueError(f"conditional edge references unknown node {t!r}")
        for name in self.nodes:
            if name not in self.edges and name not in self.branches:
                raise ValueError(f"node {name!r} has no outgoing edge (add an edge to END)")
        return CompiledGraph(self, checkpointer, set(interrupt_before), set(interrupt_after), recursion_limit)


class CompiledGraph(Runnable):
    def __init__(self, graph: StateGraph, checkpointer, interrupt_before, interrupt_after, recursion_limit):
        self.graph = graph
        self.checkpointer = checkpointer
        self.interrupt_before = interrupt_before
        self.interrupt_after = interrupt_after
        self.recursion_limit = recursion_limit

    def _apply(self, state: dict, update: dict | None) -> dict:
        if update is None:
            return state
        if not isinstance(update, dict):
            raise TypeError(f"node must return a dict of state updates, got {type(update).__name__}")
        for key, value in update.items():
            reducer = self.graph.reducers.get(key)
            if reducer is None:
                state[key] = value
            elif key in state:
                state[key] = reducer(state[key], value)
            elif key in self.graph.list_fields:
                state[key] = reducer([], value)
            else:
                state[key] = value
        return state

    def _successors(self, node: str, state: dict) -> list[str]:
        nxt = list(self.graph.edges.get(node, []))
        if node in self.graph.branches:
            router, path_map = self.graph.branches[node]
            result = router(state)
            for key in result if isinstance(result, (list, tuple, set)) else [result]:
                target = path_map[key] if path_map else key
                if target not in self.graph.nodes and target != END:
                    raise ValueError(f"router of {node!r} returned unknown target {target!r}")
                nxt.append(target)
        return nxt

    @staticmethod
    def _thread(config):
        return (config or {}).get("thread_id")

    def _save(self, config, state, pending, step):
        thread = self._thread(config)
        if self.checkpointer is not None and thread is not None:
            self.checkpointer.put(thread, {"state": state, "next": list(pending), "step": step})

    def get_state(self, config) -> dict | None:
        if self.checkpointer is None:
            return None
        return self.checkpointer.get(self._thread(config))

    def update_state(self, config, values: dict):
        """Edit a paused/saved thread (e.g. a human correcting the agent's next action)."""
        snap = self.get_state(config)
        if snap is None:
            raise ValueError("no saved state for this thread")
        snap["state"] = self._apply(snap["state"], values)
        self._save(config, snap["state"], snap["next"], snap["step"])

    def _execute(self, input, config, result: dict) -> Iterator[tuple[str, Any]]:
        config = config or {}
        limit = config.get("recursion_limit", self.recursion_limit)
        saved = self.get_state(config) if self._thread(config) is not None else None
        resuming = False
        if input is None:
            if not saved or not saved["next"]:
                raise ValueError("nothing to resume: no interrupted run for this thread")
            state, pending, step, resuming = saved["state"], saved["next"], saved["step"], True
        else:
            state = saved["state"] if saved else {}
            for f in self.graph.list_fields:
                state.setdefault(f, [])
            state = self._apply(state, input)
            pending, step = self._successors(START, state), 0

        result["interrupted"] = None
        while True:
            pending = list(dict.fromkeys(n for n in pending if n != END))
            if not pending:
                break
            if step >= limit:
                raise GraphRecursionError(f"recursion limit {limit} reached; set config['recursion_limit']")
            if not resuming and self.interrupt_before.intersection(pending):
                self._save(config, state, pending, step)
                result["interrupted"] = pending
                break
            resuming = False
            snapshot = copy.copy(state)
            updates = []
            for node in pending:
                update = _call_node(self.graph.nodes[node], snapshot, config)
                updates.append((node, update))
                yield node, update
            for _, update in updates:
                state = self._apply(state, update)
            executed = pending
            pending = [t for node in executed for t in self._successors(node, state)]
            step += 1
            self._save(config, state, pending, step)
            if self.interrupt_after.intersection(executed) and any(n != END for n in pending):
                result["interrupted"] = pending
                break
        result["state"] = state
        if result["interrupted"] is None:
            self._save(config, state, [], step)

    def stream(self, input, config=None) -> Iterator[dict]:
        """Yield ``{node_name: update}`` after each node runs."""
        result: dict = {}
        for node, update in self._execute(input, config, result):
            yield {node: update}

    def invoke(self, input, config=None) -> dict:
        result: dict = {}
        for _ in self._execute(input, config, result):
            pass
        return result["state"]

    def draw_mermaid(self) -> str:
        lines = ["graph TD"]
        for src, targets in self.graph.edges.items():
            lines.extend(f"    {src} --> {t}" for t in targets)
        for src, (_, path_map) in self.graph.branches.items():
            for key, target in (path_map or {}).items():
                lines.append(f"    {src} -.{key}.-> {target}")
        return "\n".join(lines)
