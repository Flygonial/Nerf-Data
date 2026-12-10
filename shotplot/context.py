"""Pipeline context: a keyed store of intermediate results."""
from typing import Iterable


class Context:
    def __init__(self):
        self._data = {}
        self._producers = {}

    def get(self, key):
        if key not in self._data:
            raise KeyError(f"'{key}' not produced yet (needed by ...)")
        return self._data[key]

    def set(self, key, value, producer: str):
        self._data[key] = value
        self._producers[key] = producer

    def has(self, key) -> bool:
        return key in self._data

    def drop(self, keys: Iterable[str]) -> None:
        for k in keys:
            self._data.pop(k, None)
            self._producers.pop(k, None)

    def snapshot(self) -> "Context":
        """Shallow copy: stages replace their outputs and never mutate them."""
        snap = Context()
        snap._data = dict(self._data)
        snap._producers = dict(self._producers)
        return snap

    def producer(self, key):
        return self._producers.get(key)
