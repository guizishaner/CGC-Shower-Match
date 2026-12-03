"""Coordinate quadrature, cache loading and integration recipes."""

import ctypes as ct
import math
import numpy as np
import os
from functools import lru_cache
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.special import k1e
from tempfile import NamedTemporaryFile

from generator.kernels.inclusive import panels

SOURCE = Path(__file__).resolve().parents[2]


LEVELS = ("coarse", "fine", "refined")


ANGLE_INTERVALS = np.pi * np.array([0.0, 0.025, 0.08, 0.2, 0.4, 0.6, 0.8, 0.92, 0.975, 1.0])


def directory():
    return Path(os.environ.get("GBW_KERNEL_CACHE", SOURCE / "results/cache/mgbw")).resolve()


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class CoordinateIntegral:
    """Evaluate the finite coordinate integrand and its cosine coefficients."""

    def __init__(self, library, degree, theta_count, split_scale):
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        count = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
        self.library = ct.CDLL(os.fspath(library))
        self.evaluate = self.library.evaluate_coordinate
        self.evaluate.restype = ct.c_int
        self.evaluate.argtypes = [
            pointer, ct.c_int, pointer, pointer, ct.c_int, pointer, pointer, ct.c_int,
            pointer, pointer, ct.c_int, ct.c_double, ct.c_double, pointer, count,
        ]
        self.gamma_axis = np.linspace(math.log(1e-7), math.log(1e4), 6145)
        radius = np.exp(self.gamma_axis)
        gamma = radius - np.log(radius * k1e(radius))
        self.gamma_coeff = np.ascontiguousarray(CubicSpline(self.gamma_axis, gamma).c.T)
        self.split_scale = split_scale
        self.degree = degree
        theta, weight = panels(ANGLE_INTERVALS, theta_count // (len(ANGLE_INTERVALS) - 1))
        if len(theta) != theta_count:
            raise ValueError("Use a complete outer angular rule")
        self.cos_theta, self.sin_theta = np.cos(theta), np.sin(theta)
        cosines = np.cos(theta[:, None] * np.arange(degree + 1))
        self.projection = weight[:, None] * cosines / math.pi
        self.unmix = np.linalg.solve(cosines.T @ self.projection, np.eye(degree + 1))

    @staticmethod
    @lru_cache(maxsize=12)
    def rule(order):
        return np.polynomial.legendre.leggauss(order)

    def points(self, geometry, orders):
        x, wx = self.rule(orders[0])
        y, wy = self.rule(orders[1])
        geometry = np.ascontiguousarray(geometry, dtype=np.float64)
        values = np.empty(len(geometry))
        work = np.zeros(len(geometry), dtype=np.uint64)
        failed = self.evaluate(
            geometry, len(geometry), x, wx, len(x), y, wy, len(y), self.gamma_axis, self.gamma_coeff,
            len(self.gamma_axis) - 1, 1 / (self.gamma_axis[1] - self.gamma_axis[0]),
            self.split_scale, values, work,
        )
        if failed or not np.isfinite(values).all():
            raise ArithmeticError(f"Coordinate quadrature failed at {geometry[failed-1]}")
        return values

    def modes(self, d, r, orders, *, orthogonal):
        r = np.asarray(r)
        result = np.zeros((len(r), self.degree + 1))
        if d == 0:
            result[:, 0] = self.points(np.column_stack((r, r, r * 0)), orders)
            return result
        zero = r == 0
        if zero.any():
            result[zero, 0] = self.points([(d, 0, 0)], orders)[0]
        rr = r[~zero, None]
        if rr.size:
            w = np.hypot(d + rr * self.cos_theta, rr * self.sin_theta)
            angle = np.arctan2(d * self.sin_theta, rr + d * self.cos_theta)
            geometry = np.column_stack((w.ravel(), np.broadcast_to(rr, w.shape).ravel(), angle.ravel()))
            raw = self.points(geometry, orders).reshape(w.shape) @ self.projection
            if orthogonal:
                raw = raw @ self.unmix
                raw[:, 1:] *= .5
            result[~zero] = raw
        return result


CACHE_NAME = "k1_h"


SCHEME = "mgbw-sparse-harmonics-v1"


BASE = 72


MAX_MODE = 324


def axis(values):
    points = np.asarray(values, dtype=np.float64)
    if (points.ndim != 1 or len(points) < 2 or points[0] != 0
            or not np.isfinite(points).all() or np.any(np.diff(points) <= 0)):
        raise ValueError("Invalid H coordinate axis")
    return points


def support(rule, size):
    ranges = rule["ranges"]
    stops = 0
    rows = []
    for start, stop in ranges:
        if type(start) is not int or type(stop) is not int or not stops <= start < stop <= size:
            raise ValueError("Overlapping or invalid H coordinate ranges")
        rows.append(np.arange(start, stop))
        stops = stop
    if not rows:
        raise ValueError("Empty H coordinate rule")
    return np.concatenate(rows)


class CoordinatePlan:
    def __init__(self, recipe):
        self.d, self.r = axis(recipe["d"]), axis(recipe["r"])
        self.d_prior, self.r_prior = axis(recipe["d_prior"]), axis(recipe["r_prior"])
        for old, new in ((self.d_prior, self.d), (self.r_prior, self.r)):
            if old[-1] != new[-1] or not np.isin(old, new).all():
                raise ValueError("The H spacing comparison requires nested coordinate axes")
        self.split_scale = recipe["split_scale"]
        if not math.isfinite(self.split_scale) or self.split_scale <= 0:
            raise ValueError("Invalid H local subtraction scale")
        size = len(self.d) * len(self.r)
        order = tuple((*recipe["low"], *recipe["high"], recipe["extension"]))
        self.ids = tuple(support(rule, size) for rule in order)
        self.shuffled = tuple(np.random.default_rng(i).permutation(ids) for i, ids in enumerate(self.ids))
        nlow = len(recipe["low"])
        self.base_support = self.ids[:nlow]
        self.extra_support = self.ids[nlow:-1]
        self.extension = self.ids[-1]
        self.exterior = np.asarray(recipe["exterior"], dtype=np.int64)
        if len(np.unique(self.exterior)) != len(self.exterior) or not np.isin(self.exterior, self.extension).all():
            raise ValueError("Invalid exterior nodes for the high harmonic check")
        if not np.array_equal(np.sort(np.concatenate(self.base_support)), np.arange(size)):
            raise ValueError("Incomplete or overlapping low harmonic support")
        self.coverage = np.full(size, BASE, dtype=np.int16)
        for rule, indices in zip(recipe["high"], self.extra_support, strict=True):
            if self.coverage[indices].max() != BASE or not BASE < rule["modes"] < MAX_MODE:
                raise ValueError("Overlapping or invalid high harmonic support")
            self.coverage[indices] = rule["modes"]
        if recipe["extension"]["modes"] != MAX_MODE:
            raise ValueError("The H extension requires modes through 324")
        self.rules = []
        for i, rule in enumerate(order):
            degree, theta, inner = rule["modes"], rule["theta"], tuple(rule["inner"])
            if (not type(degree) is int or not BASE <= degree <= MAX_MODE
                    or not type(theta) is int or theta <= degree or theta % (len(ANGLE_INTERVALS) - 1)
                    or len(inner) != 2 or any(type(n) is not int or n <= 0 for n in inner)):
                raise ValueError("Invalid angular or inner H quadrature order")
            self.rules.append((degree, theta, inner, i >= nlow, i == len(order) - 1))

    def tasks(self, shards, rank):
        # A fixed permutation spreads the expensive near-axis knots across ranks.
        return (ids[rank::shards] for ids in self.shuffled)
