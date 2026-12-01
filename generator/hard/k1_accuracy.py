"""Adaptive evaluation of the finite MGBW four-point entry during table builds."""

from functools import lru_cache
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..inputs.dipole import MGBW
from .k1_four_point import FourPoint, four_point_rules, hankel_weights, inelastic_companion
from .table_coefficients import transverse_pair


SCHEME = "mgbw-adaptive-coordinate-v1"
LEVELS = ("coarse", "fine", "half", "quarter", "tail")


class W4Estimate(NamedTuple):
    value: float
    error: float
    level: str
    dps_order: int
    within_budget: bool


def nested_indices(parent, extended):
    indices = np.searchsorted(extended, parent)
    if np.any(indices >= len(extended)) or not np.array_equal(extended[indices], parent):
        raise ValueError("The coordinate harmonics must retain the previous spatial nodes")
    return indices


def comparison_bands(axes):
    """Use the last spacing comparison that resolved each spatial interval."""
    base = axes[1]
    labels = np.ones(len(base) - 1, dtype=int)
    previous = np.ones(len(labels), dtype=int)
    for level, axis in enumerate(axes[2:], 2):
        current = np.diff(nested_indices(base, axis))
        labels[current > previous] = level
        previous = current
    cuts = np.r_[0, 1 + np.flatnonzero(np.diff(labels)), len(labels)]
    return tuple((int(labels[i]), (base[i], base[j])) for i, j in zip(cuts[:-1], cuts[1:]))


class RefinedRules:
    """Restore the nested width-independent meshes from a single shared archive."""

    def __init__(self, path):
        coarse, fine = four_point_rules()
        with np.load(path, allow_pickle=False) as data:
            d, r, modes = data["d"], data["r"], data["modes"]
            scale = float(data["split_scale"])
            quarter_r, old_r = data["quarter_r"], data["old_tail_r"]
            half_d, half_r = data["half_d"], data["half_r"]
            if scale != fine.split_scale or scale != coarse.split_scale:
                raise ValueError("MGBW coordinate rules use different local subtraction scales")
            if np.any(data["theta_projection"] <= 144):
                raise ValueError("The refined coordinate archive must include higher angular projections")
            tail = FourPoint.from_coefficients(d, r, modes, scale, path)
            quarter_modes = modes[:, :, nested_indices(quarter_r, r)].copy()
            quarter_modes[:, :, nested_indices(old_r, quarter_r)] = data["old_tail_modes"]
            quarter = FourPoint.from_coefficients(d, quarter_r, quarter_modes, scale, path)
            half_modes = quarter_modes[:, nested_indices(half_d, d)[:, None],
                                       nested_indices(half_r, quarter_r)]
            half = FourPoint.from_coefficients(half_d, half_r, half_modes, scale, path)
            self.anchor_error = data["anchor_mode_error"]
            self.anchor_band = (float(old_r[0]), float(old_r[-1]))
        if (self.anchor_error.shape != (tail.modes + 1,) or np.any(self.anchor_error < 0)
                or not np.isfinite(self.anchor_error).all()):
            raise ValueError("Invalid higher-order projection errors in the shared coordinate archive")
        self.rules = (coarse, fine, half, quarter, tail)
        if any(a.modes != fine.modes for a in self.rules[2:]):
            raise ValueError("All fine coordinate levels must use the same harmonic convention")
        for low, high in zip(self.rules[1:], self.rules[2:]):
            for old_axis, axis in ((low.d, high.d), (low.r, high.r)):
                nested_indices(old_axis, axis)
                if axis[-1] != old_axis[-1]:
                    raise ValueError("Refinement must preserve the dimensionless integration domain")
        self.bands = {
            j: (comparison_bands([s.d for s in self.rules[:j + 1]]),
                comparison_bands([s.r for s in self.rules[:j + 1]]))
            for j in range(2, len(self.rules))
        }
        self.d_resampling = [None, fine.axis_d(coarse.d)]
        self.d_resampling.extend(nested_indices(low.d, high.d)
                                 for low, high in zip(self.rules[1:], self.rules[2:]))


@lru_cache(maxsize=1)
def refined_rules():
    from .coordinate_cache import directory

    return RefinedRules(directory() / "k1_refined.npz")


class CoordinatePoint:
    """Contract the fixed-geometry Fourier kernel at successive resolutions."""

    def __init__(self, p, q, beta):
        momentum = p + q
        self.p = math.sqrt(float(p @ p) / beta)
        self.k = math.sqrt(float(momentum @ momentum) / beta)
        self.angle = math.atan2(float(p[0] * momentum[1] - p[1] * momentum[0]), float(p @ momentum))
        self.normalization = 1 / (4 * math.pi**2 * beta**2)
        self.profiles = {}

    def add(self, level, mesh):
        cap = min(mesh.modes, math.ceil(self.k * mesh.r[-1] + 24))
        d = hankel_weights(mesh.d, self.p, cap, mesh.axis_d)
        r = hankel_weights(mesh.r, self.k, cap, mesh.axis_r)
        phase = np.cos(np.arange(cap + 1) * (self.angle + math.pi)) * self.normalization
        phase[1:] *= 2
        d *= phase[:, None]
        left = np.einsum("md,mdr->mr", d, mesh.coefficients[:cap + 1], optimize=True)
        terms = np.sum(left * r, axis=1)
        self.profiles[level] = d, r, left, float(np.sum(terms))
        return self.profiles[level][3], float(np.sum(abs(terms[-6:]))) if len(terms) > 12 else 0.0

    def radial_part(self, ladder, level, interval):
        mesh = ladder.rules[level]
        _, _, left, _ = self.profiles[level]
        weights = hankel_weights(mesh.r, self.k, len(left) - 1, mesh.axis_r, interval)
        return float(np.sum(left * weights))

    def d_difference(self, ladder, level, interval):
        low, high = ladder.rules[level - 1:level + 1]
        d, r, _, _ = self.profiles[level]
        cap = len(d) - 1
        projected = np.einsum("mdr,mr->md", high.coefficients[:cap + 1], r, optimize=True)
        mapping = ladder.d_resampling[level]
        thinned = projected @ mapping.T if level == 1 else projected[:, mapping]
        phase = np.cos(np.arange(cap + 1) * (self.angle + math.pi)) * self.normalization
        phase[1:] *= 2
        high_weight = hankel_weights(high.d, self.p, cap, high.axis_d, interval)
        low_weight = hankel_weights(low.d, self.p, cap, low.axis_d, interval)
        return float(np.sum(phase[:, None] * high_weight * projected)
                     - np.sum(phase[:, None] * low_weight * thinned))

    def mesh_error(self, ladder, level, difference):
        d_bands, r_bands = ladder.bands[level]
        # A new mesh only replaces the comparisons on the intervals that it refined.
        d_error = math.fsum(abs(self.d_difference(ladder, j, interval)) for j, interval in d_bands)
        r_error = math.fsum(abs(self.radial_part(ladder, j, interval)
                               - self.radial_part(ladder, j - 1, interval))
                            for j, interval in r_bands)
        bound = 2 * max(abs(difference), d_error + r_error)
        if level == len(ladder.rules) - 1:
            mesh = ladder.rules[level]
            d, r, _, _ = self.profiles[level]
            lo, hi = ladder.anchor_band
            touched = (mesh.r >= lo) & (mesh.r <= hi)
            bound += float(np.dot(np.sum(abs(d), axis=1) * np.sum(abs(r[:, touched]), axis=1),
                                  ladder.anchor_error[:len(d)]))
        return bound


class AdaptiveFourPoint:
    """Escalate the numerically limiting component without rebuilding other entries."""

    def __init__(self, config):
        self.dipole = MGBW(config["target"])
        self.mu0 = config["hard"]["mu0_GeV"]
        self.relative = config["numerics"]["event_relative"]

    def evaluate(self, coords):
        p1, p2, phi, xh = coords
        _, quark, gluon = transverse_pair(p1, p2, phi)
        p, q = np.asarray(quark), np.asarray(gluon)
        beta = float(self.dipole.beta(xh))
        coarse, fine = four_point_rules()
        spatial = CoordinatePoint(p, q, beta)
        old, _ = spatial.add(0, coarse)
        current, tail = spatial.add(1, fine)
        coordinate_error = 2 * (abs(current - old) + tail)
        low, _ = inelastic_companion(p, q, beta, self.mu0, fine.split_scale, 20)
        dps, remainder = inelastic_companion(p, q, beta, self.mu0, fine.split_scale, 32)
        momentum_error = 2 * abs(dps - low) + remainder
        level, order = 1, 32
        while True:
            value = math.fsum((current, dps))
            error = coordinate_error + momentum_error
            if not math.isfinite(value) or not 0 <= error < math.inf:
                raise ArithmeticError("Nonfinite finite-inelastic estimate")
            budget = self.relative * abs(value)
            if error <= budget:
                return W4Estimate(value, error, LEVELS[level], order, True)
            can_refine = level + 1 < len(LEVELS)
            if order == 32 and (momentum_error > coordinate_error
                                or (not can_refine and coordinate_error <= budget)):
                high_dps, remainder = inelastic_companion(p, q, beta, self.mu0, fine.split_scale, 64)
                momentum_error = 2 * abs(high_dps - dps) + remainder
                dps, order = high_dps, 64
            elif can_refine:
                ladder = refined_rules()
                level += 1
                previous = current
                current, tail = spatial.add(level, ladder.rules[level])
                coordinate_error = spatial.mesh_error(ladder, level, current - previous) + 2 * tail
            else:
                return W4Estimate(value, error, LEVELS[level], order, False)
