"""Observable, validated parameters with metadata for GUI generation."""
from __future__ import annotations

from typing import Callable, Iterator

_KINDS = ("float", "int", "bool", "str", "choice")


class Parameter:
    """A single named, validated value that notifies subscribers on change."""

    def __init__(self, key: str, label: str, default, *, kind: str = "float",
                 min=None, max=None, step=None, units: str = "",
                 choices: list | None = None, description: str = "",
                 allow_none: bool = False):
        if kind not in _KINDS:
            raise ValueError(f"unknown parameter kind {kind!r} for {key!r}")
        self.key = key
        self.label = label
        self.kind = kind
        self.min = min
        self.max = max
        self.step = step
        self.units = units
        self.choices = list(choices) if choices is not None else None
        self.description = description
        self.allow_none = allow_none
        self._listeners: list[Callable[[Parameter], None]] = []
        self.default = self._validate(default)
        self._value = self._validate(default)

    @property
    def value(self):
        """Current value. Container kinds return a copy, so mutating it never
        changes the stored value behind the subscribers' back."""
        return self._copy(self._value)

    def _copy(self, v):
        return v

    def _validate(self, v):
        if v is None:
            if self.allow_none:
                return None
            raise ValueError(f"parameter {self.key!r} does not accept None")
        return self._coerce(v)

    def _coerce(self, v):
        k = self.kind
        if k == "choice":
            if self.choices is None or v not in self.choices:
                raise ValueError(
                    f"{v!r} is not a valid choice for {self.key!r}: {self.choices}")
            return v
        if k == "str":
            return str(v)
        if k == "bool":
            return bool(v)
        v = int(v) if k == "int" else float(v)
        if self.min is not None and v < self.min:
            v = type(v)(self.min)
        if self.max is not None and v > self.max:
            v = type(v)(self.max)
        return v

    def set(self, v) -> None:
        new = self._validate(v)
        if new == self._value:
            return
        self._value = new
        for fn in list(self._listeners):
            fn(self)

    def reset(self) -> None:
        self.set(self.default)

    def subscribe(self, fn: Callable[[Parameter], None]) -> None:
        self._listeners.append(fn)

    def unsubscribe(self, fn: Callable[[Parameter], None]) -> None:
        self._listeners.remove(fn)

    def to_json(self):
        return self.value

    def from_json(self, v) -> None:
        self.set(v)


class PointParameter(Parameter):
    """An (x, y) pair of floats."""

    def __init__(self, key, label, default, **kw):
        kw.setdefault("kind", "float")
        super().__init__(key, label, default, **kw)

    def _coerce(self, v):
        if len(v) != 2:
            raise ValueError(f"{self.key!r} needs 2 coordinates, got {len(v)}")
        return (float(v[0]), float(v[1]))

    def to_json(self):
        return None if self.value is None else list(self.value)


class ColorRangeListParameter(Parameter):
    """List of (lower, upper) HSV triples; H clamped to 0-179, S/V to 0-255."""

    _LIMITS = (179, 255, 255)

    def __init__(self, key, label, default, **kw):
        super().__init__(key, label, default, **kw)

    def _triple(self, t):
        if len(t) != 3:
            raise ValueError(f"{self.key!r}: HSV triple needs 3 values, got {len(t)}")
        return tuple(max(0, min(lim, int(c))) for c, lim in zip(t, self._LIMITS))

    def _coerce(self, v):
        out = []
        for pair in v:
            if len(pair) != 2:
                raise ValueError(f"{self.key!r}: range must be (lower, upper)")
            out.append((self._triple(pair[0]), self._triple(pair[1])))
        return out

    def _copy(self, v):
        return None if v is None else list(v)  # items are immutable tuples

    def to_json(self):
        if self._value is None:
            return None
        return [[list(lo), list(hi)] for lo, hi in self._value]


class IntMapParameter(Parameter):
    """Mapping of int -> non-negative int; JSON keys are strings."""

    def __init__(self, key, label, default, **kw):
        super().__init__(key, label, default, **kw)

    def _coerce(self, v):
        out = {}
        for k, n in dict(v).items():
            n = int(n)
            if n < 0:
                raise ValueError(f"{self.key!r}: value for {k!r} must be >= 0")
            out[int(k)] = n
        return out

    def _copy(self, v):
        return None if v is None else dict(v)

    def to_json(self):
        if self._value is None:
            return None
        return {str(k): n for k, n in self._value.items()}


class ParameterSet:
    """A named collection of Parameters."""

    def __init__(self, name: str, params: list[Parameter]):
        self.name = name
        self._params: dict[str, Parameter] = {}
        for p in params:
            if p.key in self._params:
                raise ValueError(f"duplicate parameter key {p.key!r} in {name!r}")
            self._params[p.key] = p

    def __getitem__(self, key: str) -> Parameter:
        return self._params[key]

    def __iter__(self) -> Iterator[Parameter]:
        return iter(self._params.values())

    def value(self, key: str):
        return self._params[key].value

    def values(self) -> dict:
        return {k: p.value for k, p in self._params.items()}

    def update(self, **kw) -> None:
        for k, v in kw.items():
            self._params[k].set(v)

    def subscribe_all(self, fn: Callable[[Parameter], None]) -> None:
        for p in self._params.values():
            p.subscribe(fn)

    def to_json(self) -> dict:
        return {k: p.to_json() for k, p in self._params.items()}

    def from_json(self, d: dict) -> None:
        for k in d:
            if k not in self._params:
                raise KeyError(f"unknown parameter {k!r} in set {self.name!r}")
        for k, v in d.items():
            self._params[k].from_json(v)
