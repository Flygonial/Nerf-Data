"""Built-in metrics; thin wrappers over ShotGroup statistics."""
from .base import DEFAULT_REGISTRY, Metric


def _define(registry, name, label, units, kind, description, fn):
    cls = type(
        "".join(p.title() for p in name.split("_")) + "Metric",
        (Metric,),
        {
            "name": name, "label": label, "units": units, "kind": kind,
            "description": description,
            "compute": lambda self, group, range_mm: self._value(fn(group)),
        },
    )
    registry.register(cls)
    return cls


def _point(group):
    c = group.centroid()
    return None if c is None else (float(c[0]), float(c[1]))


def _mrad_metric(registry, base_name, base_label, method, description):
    def compute(self, group, range_mm):
        v = getattr(group, method)()
        if v is None or range_mm is None:
            return self._value(None)
        return self._value(v / (range_mm / 1000.0))

    cls = type(
        "".join(p.title() for p in base_name.split("_")) + "MradMetric",
        (Metric,),
        {
            "name": base_name + "_mrad", "label": base_label + " (mrad)",
            "units": "mrad", "kind": "angle",
            "description": description + " in milliradians at the range",
            "compute": compute,
        },
    )
    registry.register(cls)
    return cls


def register_builtins(registry=DEFAULT_REGISTRY):
    d = lambda *a: _define(registry, *a)
    d("count", "Shots", "shots", "count", "Number of shots", lambda g: g.n)
    d("centroid", "Group center", "mm", "point", "Mean shot position", _point)
    d("extreme_spread", "Extreme spread (ES)", "mm", "length",
      "Largest distance between any two shots", lambda g: g.extreme_spread())
    d("horizontal_spread", "Horizontal spread", "mm", "length",
      "Horizontal extent of the group", lambda g: g.horizontal_spread())
    d("vertical_spread", "Vertical spread", "mm", "length",
      "Vertical extent of the group", lambda g: g.vertical_spread())
    d("sigma_x", "σx (horizontal SD)", "mm", "length",
      "Sample SD of x", lambda g: g.sigma_x())
    d("sigma_y", "σy (vertical SD)", "mm", "length",
      "Sample SD of y", lambda g: g.sigma_y())
    d("sigma_radial", "Radial σ", "mm", "length",
      "sqrt((sx^2+sy^2)/2)", lambda g: g.sigma_radial())
    d("mean_radius", "Mean radius", "mm", "length",
      "Mean distance to group center", lambda g: g.mean_radius())
    d("cep", "CEP (50% radius)", "mm", "length",
      "Median distance to group center", lambda g: g.cep())
    d("r95", "R95 radius", "mm", "length",
      "2.45 x radial sigma", lambda g: g.r95())
    d("cov_ellipse", "95% ellipse (semi-axes, tilt)", "mm/deg", "ellipse",
      "95% covariance ellipse (semi-major, semi-minor, angle)",
      lambda g: g.cov_ellipse())
    d("legacy_avg_dist_to_center", "Average distance to center (legacy)", "mm",
      "length", "Legacy mean radius", lambda g: g.legacy_avg_dist_to_center())
    d("legacy_std_of_radii", "Std of distance to center (legacy)", "mm",
      "length", "Legacy population SD of radii", lambda g: g.legacy_std_of_radii())
    m = lambda *a: _mrad_metric(registry, *a)
    m("extreme_spread", "Extreme spread (ES)", "extreme_spread", "Extreme spread")
    m("sigma_radial", "Radial σ", "sigma_radial", "Radial sigma")
    m("mean_radius", "Mean radius", "mean_radius", "Mean radius")
    m("cep", "CEP (50% radius)", "cep", "CEP")
    m("r95", "R95 radius", "r95", "R95 radius")


register_builtins()
