"""Hankel transform of the finite K1 four-point kernel and local DPS companion."""

from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import jv, k0, k1

from .k1_inclusive import adjoint, fundamental, panels, rule


ANGLE_INTERVALS = np.pi * np.array([0.0, 0.025, 0.08, 0.2, 0.4, 0.6, 0.8, 0.92, 0.975, 1.0])


def hankel_weights(axis, momentum, modes, interpolation, interval=None, *, factors=None):
    """Integrate the cubic interpolant with Bessel oscillations resolved."""
    order = 9
    x, w = rule(order)
    lower, upper = axis[:-1], axis[1:]
    if interval is not None:
        lower = np.maximum(lower, interval[0])
        upper = np.minimum(upper, interval[1])
        active = upper > lower
        lower, upper = lower[active], upper[active]
    width = upper - lower
    n = np.maximum(1, np.ceil(momentum * width / np.pi).astype(int))
    idx = np.repeat(np.arange(len(width)), n)
    offsets = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
    step = width[idx] / n[idx]
    points = (lower[idx, None] + step[:, None] * (offsets[:, None] + x)).ravel()
    measure = (step[:, None] * w).ravel() * points
    # The final axis is mode, so each row can be contracted with K_m.
    argument = momentum * points
    bessel = (jv(np.arange(modes + 1)[:, None], argument[None, :])
              if factors is None else factors(argument, modes))
    return (bessel * measure) @ interpolation(points)


class FourPoint:
    def __init__(self, level):
        from .coordinate_cache import directory

        path = directory() / f"k1_{level}.npz"
        with np.load(path, allow_pickle=False) as table:
            self.d = table["d"]
            self.r = table["r"]
            self.split_scale = float(table["split_scale"])
            self.coefficients = table["coefficients"].transpose(2, 0, 1).copy()
            theta_order = int(table["theta_order"]) // (len(ANGLE_INTERVALS) - 1)
        self.modes = self.coefficients.shape[0] - 1
        self.prepare_axes()
        theta, weight = panels(ANGLE_INTERVALS, theta_order)
        cosines = np.cos(theta[:, None] * np.arange(self.modes + 1))
        gram = cosines.T @ (weight[:, None] * cosines) / math.pi
        # Undo the cross-talk between resolved harmonics on the discrete
        # angular rule. A constant sample must transform only into m=0.
        interior = self.coefficients[:, 1:, 1:].copy()
        solved = np.linalg.solve(gram, interior.reshape(self.modes + 1, -1))
        solved[1:] *= 0.5
        self.coefficients[:, 1:, 1:] = solved.reshape(interior.shape)

    @classmethod
    def from_modes(cls, path):
        """Load an orthogonalized coordinate mesh in the transform convention."""
        with np.load(path, allow_pickle=False) as table:
            return cls.from_coefficients(table["d"], table["r"], table["modes"],
                                         float(table["split_scale"]), path)

    @classmethod
    def from_coefficients(cls, d, r, modes, split_scale, source):
        for axis in (d, r):
            if (axis.ndim != 1 or len(axis) < 2 or axis[0] != 0
                    or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0)):
                raise ValueError(f"Invalid coordinate mesh in {source}")
        if (modes.ndim != 3 or modes.shape[0] < 1
                or modes.shape[1:] != (len(d), len(r))
                or not np.isrealobj(modes) or not np.isfinite(modes).all()
                or not math.isfinite(split_scale) or split_scale <= 0):
            raise ValueError(f"Invalid coordinate harmonics in {source}")
        result = cls.__new__(cls)
        result.d, result.r, result.coefficients, result.split_scale = d, r, modes, split_scale
        result.modes = len(modes) - 1
        result.prepare_axes()
        return result

    def prepare_axes(self):
        self.axis_d = CubicSpline(self.d, np.eye(len(self.d)), axis=0)
        self.axis_r = CubicSpline(self.r, np.eye(len(self.r)), axis=0)

    def transform(self, p, k, angle):
        # For small imbalance highly oscillatory angular modes are suppressed.
        cap = min(self.modes, math.ceil(k * self.r[-1] + 24))
        dp = hankel_weights(self.d, p, cap, self.axis_d)
        rp = hankel_weights(self.r, k, cap, self.axis_r)
        kw = self.coefficients[: cap + 1]
        terms = np.einsum("md,mdr,mr->m", dp, kw, rp, optimize=True)
        m = np.arange(len(terms))
        terms *= np.cos(m * (angle + math.pi))
        terms[1:] *= 2
        return terms / (8 * math.pi**4)


@lru_cache(maxsize=1)
def four_point_rules():
    return FourPoint("coarse"), FourPoint("fine")


def companion(p, q, mu, split_scale, order):
    """Pair local logarithmic transform with the original finite DPS term."""
    pn, qn = np.linalg.norm(p), np.linalg.norm(q)
    g0 = fundamental(pn * pn) * adjoint(qn * qn)
    max_n = 42 / split_scale
    radial = [0.0, 0.0002, 0.002, 0.02, 0.1, 0.5, 1, 2, 4, 8, 14, 22, max_n, mu]
    for k in (pn, qn):
        radial.extend(k + d for d in (-2, -1, -0.3, 0, 0.3, 1, 2) if 0 < k + d < max_n)
    radial = [z for z in radial if z <= max_n]
    n, w = panels(radial, order)
    angles = [0.0, math.tau]
    for v in (-p, q):
        phi = math.atan2(v[1], v[0]) % math.tau
        for d in (-0.6, -0.18, -0.05, 0.0, 0.05, 0.18, 0.6):
            angles.append((phi + d) % math.tau)
    theta, tw = panels(angles, order)
    nv = n[:, None, None] * np.column_stack((np.cos(theta), np.sin(theta)))[None, :, :]
    one = np.sum((p + nv) ** 2, axis=-1)
    two = np.sum((q - nv) ** 2, axis=-1)
    g = (fundamental(one) * adjoint(two)) @ (tw / math.tau)
    integrand = split_scale * n * k1(split_scale * n) * g - np.where(n < mu, g0, 0.0)
    return float(np.dot(w, integrand / n) / math.pi), float(
        fundamental(0.0) * adjoint(0.0) * k0(split_scale * max_n) / math.pi
    )


def inelastic_transform(p, q, beta, table):
    """Return the coordinate integral and the size of its highest included modes."""
    momentum = p + q
    p2, k2 = float(p @ p), float(momentum @ momentum)
    a, b = math.sqrt(p2 / beta), math.sqrt(k2 / beta)
    angle = math.atan2(float(p[0] * momentum[1] - p[1] * momentum[0]), float(p @ momentum))
    terms = table.transform(a, b, angle)
    normalization = 2 * math.pi**2 / beta**2
    tail = float(np.sum(abs(terms[-6:]))) if len(terms) > 12 else 0.0
    return normalization * float(np.sum(terms)), normalization * tail


def inelastic_companion(p, q, beta, mu0, split_scale, order):
    """Return the finite DPS companion and the momentum-tail estimate."""
    endpoint, tail = companion(
        p / math.sqrt(beta), q / math.sqrt(beta), mu0 / math.sqrt(beta), split_scale, order
    )
    normalization = 2 * math.pi**2 / beta**2
    return normalization * endpoint, normalization * tail


def finite_inelastic(p, q, beta, mu0, table, order):
    """Combine the subtracted inelastic transform with the finite DPS term."""
    transform, modes_tail = inelastic_transform(p, q, beta, table)
    endpoint, tail = inelastic_companion(p, q, beta, mu0, table.split_scale, order)
    return dict(
        finite_inelastic=math.fsum((transform, endpoint)),
        transform=transform,
        endpoint=endpoint,
        endpoint_tail=tail,
        last_modes_abs=modes_tail,
    )


def blocks(p, q, z, beta, hard_cut, mu0, table, order):
    """W2, W3 and W4 with local final-state and DPS subtractions."""
    momentum = p + q
    relative = p - z * momentum
    k2, p2, rel2 = float(momentum @ momentum), float(p @ p), float(relative @ relative)
    if rel2 == 0:
        raise ValueError("Exact collinear point requires its distributional limit")
    f = fundamental(k2, beta)
    j = p / (p2 + beta)
    if rel2 < hard_cut**2:
        delta = (2 * float(momentum @ relative) / z + rel2 / z**2) / (k2 + beta)
        subtracted = -f * math.expm1(-2 * math.log1p(delta))
        together = (subtracted - 2 * f * float(relative @ j)) / rel2 + f * float(j @ j)
    else:
        remainder = relative / rel2 - j
        together = f * float(remainder @ remainder)
    parts = finite_inelastic(p, q, beta, mu0, table, order)
    return dict(
        H_over_prefactor=together + parts["finite_inelastic"], combined_elastic=together, **parts
    )
