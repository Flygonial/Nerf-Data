"""Metric plugin base classes and registry."""
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class MetricValue:
    name: str
    label: str
    value: "float | tuple | None"
    units: str
    kind: str  # "length", "angle", "count", "point" or "ellipse"


class Metric(ABC):
    name = ""
    label = ""
    units = ""
    kind = "length"
    description = ""

    @abstractmethod
    def compute(self, group, range_mm):
        """Return a MetricValue for ``group``; value is None below min n."""

    def _value(self, value):
        return MetricValue(self.name, self.label, value, self.units, self.kind)


class MetricRegistry:
    def __init__(self):
        self._metrics = {}

    def register(self, cls):
        """Register a Metric subclass (usable as a decorator)."""
        self._metrics[cls.name] = cls()
        return cls

    def all(self):
        return list(self._metrics.values())

    def compute_all(self, group, range_mm):
        return {m.name: m.compute(group, range_mm) for m in self.all()}


DEFAULT_REGISTRY = MetricRegistry()
