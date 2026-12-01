"""Built-in metrics; thin wrappers over ShotGroup statistics.

To add a metric, subclass Metric (or _GroupMethodMetric), fill in the class
attributes and decorate with ``@DEFAULT_REGISTRY.register``.
"""
from .base import DEFAULT_REGISTRY, Metric


class _GroupMethodMetric(Metric):
    """Metric whose value is ``getattr(group, method)()``."""

    method = ""

    def compute(self, group, range_mm):
        return self._value(getattr(group, self.method)())


@DEFAULT_REGISTRY.register
class CountMetric(_GroupMethodMetric):
    """Number of shots."""

    name = "count"
    label = "Shots"
    units = "shots"
    kind = "count"
    description = "Number of shots"

    def compute(self, group, range_mm):
        return self._value(group.n)


@DEFAULT_REGISTRY.register
class CentroidMetric(_GroupMethodMetric):
    """Mean shot position."""

    name = "centroid"
    label = "Group center"
    units = "mm"
    kind = "point"
    description = "Mean shot position"

    def compute(self, group, range_mm):
        c = group.centroid()
        return self._value(None if c is None else (float(c[0]), float(c[1])))


@DEFAULT_REGISTRY.register
class ExtremeSpreadMetric(_GroupMethodMetric):
    """Largest distance between any two shots."""

    name = "extreme_spread"
    label = "Extreme spread (ES)"
    units = "mm"
    kind = "length"
    description = "Largest distance between any two shots"
    method = "extreme_spread"


@DEFAULT_REGISTRY.register
class HorizontalSpreadMetric(_GroupMethodMetric):
    """Horizontal extent of the group."""

    name = "horizontal_spread"
    label = "Horizontal spread"
    units = "mm"
    kind = "length"
    description = "Horizontal extent of the group"
    method = "horizontal_spread"


@DEFAULT_REGISTRY.register
class VerticalSpreadMetric(_GroupMethodMetric):
    """Vertical extent of the group."""

    name = "vertical_spread"
    label = "Vertical spread"
    units = "mm"
    kind = "length"
    description = "Vertical extent of the group"
    method = "vertical_spread"


@DEFAULT_REGISTRY.register
class SigmaXMetric(_GroupMethodMetric):
    """Sample SD of x."""

    name = "sigma_x"
    label = "σx (horizontal SD)"
    units = "mm"
    kind = "length"
    description = "Sample SD of x"
    method = "sigma_x"


@DEFAULT_REGISTRY.register
class SigmaYMetric(_GroupMethodMetric):
    """Sample SD of y."""

    name = "sigma_y"
    label = "σy (vertical SD)"
    units = "mm"
    kind = "length"
    description = "Sample SD of y"
    method = "sigma_y"


@DEFAULT_REGISTRY.register
class SigmaRadialMetric(_GroupMethodMetric):
    """sqrt((sx^2+sy^2)/2)."""

    name = "sigma_radial"
    label = "Radial σ"
    units = "mm"
    kind = "length"
    description = "sqrt((sx^2+sy^2)/2)"
    method = "sigma_radial"


@DEFAULT_REGISTRY.register
class MeanRadiusMetric(_GroupMethodMetric):
    """Mean distance to group center."""

    name = "mean_radius"
    label = "Mean radius"
    units = "mm"
    kind = "length"
    description = "Mean distance to group center"
    method = "mean_radius"


@DEFAULT_REGISTRY.register
class CepMetric(_GroupMethodMetric):
    """Median distance to group center."""

    name = "cep"
    label = "CEP (50% radius)"
    units = "mm"
    kind = "length"
    description = "Median distance to group center"
    method = "cep"


@DEFAULT_REGISTRY.register
class R95Metric(_GroupMethodMetric):
    """2.45 x radial sigma."""

    name = "r95"
    label = "R95 radius"
    units = "mm"
    kind = "length"
    description = "2.45 x radial sigma"
    method = "r95"


@DEFAULT_REGISTRY.register
class CovEllipseMetric(_GroupMethodMetric):
    """95% covariance ellipse (semi-major, semi-minor, angle)."""

    name = "cov_ellipse"
    label = "95% ellipse (semi-axes, tilt)"
    units = "mm/deg"
    kind = "ellipse"
    description = "95% covariance ellipse (semi-major, semi-minor, angle)"
    method = "cov_ellipse"


@DEFAULT_REGISTRY.register
class LegacyAvgDistToCenterMetric(_GroupMethodMetric):
    """Legacy mean radius."""

    name = "legacy_avg_dist_to_center"
    label = "Average distance to center (legacy)"
    units = "mm"
    kind = "length"
    description = "Legacy mean radius"
    method = "legacy_avg_dist_to_center"


@DEFAULT_REGISTRY.register
class LegacyStdOfRadiiMetric(_GroupMethodMetric):
    """Legacy population SD of radii."""

    name = "legacy_std_of_radii"
    label = "Std of distance to center (legacy)"
    units = "mm"
    kind = "length"
    description = "Legacy population SD of radii"
    method = "legacy_std_of_radii"


def _mrad_metric(base_cls):
    """Register the milliradian variant of a length metric."""

    class _Mrad(base_cls):
        name = base_cls.name + "_mrad"
        label = base_cls.label + " (mrad)"
        units = "mrad"
        kind = "angle"
        description = base_cls.description + " in milliradians at the range"

        def compute(self, group, range_mm):
            v = getattr(group, self.method)()
            if v is None or range_mm is None or range_mm <= 0:
                return self._value(None)
            return self._value(v / (range_mm / 1000.0))

    _Mrad.__name__ = base_cls.__name__[:-len("Metric")] + "MradMetric"
    _Mrad.__qualname__ = _Mrad.__name__
    return DEFAULT_REGISTRY.register(_Mrad)


for _base in (ExtremeSpreadMetric, SigmaRadialMetric, MeanRadiusMetric,
              CepMetric, R95Metric):
    _mrad_metric(_base)
