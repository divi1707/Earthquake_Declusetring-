"""Smoothed-seismicity background shared by the ETAS fit and the simulator.

u(x) is a Gaussian kernel density with an isotropic bandwidth in km, each
kernel truncated to the study rectangle and renormalised, so u integrates to
exactly one over the region.  ``sample`` draws from that same density.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr, ndtri

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQUATOR = 111.320


class SmoothedBackground:
    def __init__(self, latitude, longitude, region: dict, bandwidth_km: float) -> None:
        self.region = region
        self.sigma = float(bandwidth_km)
        self.kx = KM_PER_DEG_LON_EQUATOR * math.cos(
            math.radians(0.5 * (region["lat_min"] + region["lat_max"]))
        )
        self.ky = KM_PER_DEG_LAT
        self.width = (region["lon_max"] - region["lon_min"]) * self.kx
        self.height = (region["lat_max"] - region["lat_min"]) * self.ky
        self.x, self.y = self._project(latitude, longitude)
        self.cdf_x = (ndtr(-self.x / self.sigma), ndtr((self.width - self.x) / self.sigma))
        self.cdf_y = (ndtr(-self.y / self.sigma), ndtr((self.height - self.y) / self.sigma))
        self.mass = (self.cdf_x[1] - self.cdf_x[0]) * (self.cdf_y[1] - self.cdf_y[0])

    def _project(self, latitude, longitude):
        x = (np.asarray(longitude, dtype=float) - self.region["lon_min"]) * self.kx
        y = (np.asarray(latitude, dtype=float) - self.region["lat_min"]) * self.ky
        return x, y

    def density(self, latitude, longitude) -> np.ndarray:
        """Density (per km^2) at the given points."""
        x, y = self._project(latitude, longitude)
        r2 = (x[:, None] - self.x[None, :]) ** 2 + (y[:, None] - self.y[None, :]) ** 2
        kernel = np.exp(-0.5 * r2 / self.sigma**2) / (2.0 * math.pi * self.sigma**2)
        return (kernel / self.mass[None, :]).mean(axis=1)

    def sample(self, n: int, rng: np.random.Generator):
        """Draw ``n`` epicentres (latitude, longitude) from the density."""
        i = rng.integers(0, self.x.size, n)
        u = rng.uniform(self.cdf_x[0][i], self.cdf_x[1][i])
        v = rng.uniform(self.cdf_y[0][i], self.cdf_y[1][i])
        x = self.x[i] + self.sigma * ndtri(u)
        y = self.y[i] + self.sigma * ndtri(v)
        return (self.region["lat_min"] + y / self.ky, self.region["lon_min"] + x / self.kx)
