"""Checkpointers persist graph state per ``thread_id`` so conversations can continue
across calls and interrupted runs can be resumed."""

import copy
import pickle
from pathlib import Path


class MemorySaver:
    def __init__(self):
        self._store: dict[str, dict] = {}

    def get(self, thread_id: str) -> dict | None:
        snap = self._store.get(thread_id)
        return copy.deepcopy(snap) if snap is not None else None

    def put(self, thread_id: str, snapshot: dict):
        self._store[thread_id] = copy.deepcopy(snapshot)

    def delete(self, thread_id: str):
        self._store.pop(thread_id, None)


class FileSaver:
    """Pickle-based on-disk checkpointer (only load files you created yourself)."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, thread_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in thread_id)
        return self.dir / f"{safe}.pkl"

    def get(self, thread_id: str) -> dict | None:
        p = self._path(thread_id)
        if not p.exists():
            return None
        with p.open("rb") as f:
            return pickle.load(f)

    def put(self, thread_id: str, snapshot: dict):
        with self._path(thread_id).open("wb") as f:
            pickle.dump(snapshot, f)

    def delete(self, thread_id: str):
        self._path(thread_id).unlink(missing_ok=True)
