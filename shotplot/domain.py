"""Domain objects: Blob, Shot, Target and ShotGroup (with statistics)."""
import csv
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Blob:
    id: int
    contour: np.ndarray
    area_px: float
    centroid_px: tuple
    circularity: float
    solidity: float
    n_hits: int = 1
    n_hits_override: Optional[int] = None

    @property
    def effective_hits(self) -> int:
        return self.n_hits if self.n_hits_override is None else self.n_hits_override


@dataclass
class Shot:
    id: int
    xy_px: tuple
    xy_mm: tuple
    blob_id: int


@dataclass
class Target:
    corners_px: np.ndarray
    width_mm: float
    height_mm: Optional[float]
    scale_mm_per_px: tuple

    def warped_to_mm(self, pts_px):
        pts = np.asarray(pts_px, dtype=float)
        sx, sy = self.scale_mm_per_px
        return pts * np.array([sx, sy])


class ShotGroup:
    def __init__(self, shots, label="", metadata=None):
        self.shots = list(shots)
        self.label = label
        self.metadata = metadata if metadata is not None else {}

    @property
    def xy_mm(self):
        if not self.shots:
            return np.zeros((0, 2))
        return np.array([s.xy_mm for s in self.shots], dtype=float).reshape(-1, 2)

    @property
    def n(self):
        return len(self.shots)

    def centroid(self):
        if self.n < 1:
            return None
        return self.xy_mm.mean(axis=0)

    def radii(self):
        if self.n < 1:
            return np.zeros(0)
        return np.linalg.norm(self.xy_mm - self.centroid(), axis=1)

    def pairwise_mm(self):
        p = self.xy_mm
        return np.linalg.norm(p[:, None, :] - p[None, :, :], axis=2)

    def extreme_spread(self):
        if self.n < 2:
            return None
        return float(self.pairwise_mm().max())

    def horizontal_spread(self):
        if self.n < 2:
            return None
        x = self.xy_mm[:, 0]
        return float(x.max() - x.min())

    def vertical_spread(self):
        if self.n < 2:
            return None
        y = self.xy_mm[:, 1]
        return float(y.max() - y.min())

    def sigma_x(self):
        return float(np.std(self.xy_mm[:, 0], ddof=1)) if self.n >= 3 else None

    def sigma_y(self):
        return float(np.std(self.xy_mm[:, 1], ddof=1)) if self.n >= 3 else None

    def sigma_radial(self):
        if self.n < 3:
            return None
        return math.sqrt((self.sigma_x() ** 2 + self.sigma_y() ** 2) / 2)

    def mean_radius(self):
        return float(self.radii().mean()) if self.n >= 1 else None

    def cep(self):
        return float(np.median(self.radii())) if self.n >= 3 else None

    def r95(self):
        s = self.sigma_radial()
        return None if s is None else 2.45 * s

    def cov_ellipse(self, k=math.sqrt(5.991)):
        """(semi_major, semi_minor, angle_deg); angle of major axis from +x toward +y."""
        if self.n < 3:
            return None
        vals, vecs = np.linalg.eigh(np.cov(self.xy_mm.T, ddof=1))
        vals = np.clip(vals, 0.0, None)
        major = vecs[:, 1]
        angle = math.degrees(math.atan2(major[1], major[0]))
        if angle <= -90.0:
            angle += 180.0
        elif angle > 90.0:
            angle -= 180.0
        return (float(k * math.sqrt(vals[1])), float(k * math.sqrt(vals[0])), angle)

    def legacy_avg_dist_to_center(self):
        if self.n < 1:
            return None
        return float(sum(self.radii()) / self.n)

    def legacy_std_of_radii(self):
        if self.n < 1:
            return None
        return float(np.std(self.radii()))

    def to_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["shot_id", "blob_id", "x_mm", "y_mm"])
            for s in self.shots:
                w.writerow([s.id, s.blob_id, s.xy_mm[0], s.xy_mm[1]])
