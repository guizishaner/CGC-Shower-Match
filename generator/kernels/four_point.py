"""Four-point integrals, convergence rules and H projection."""

import ctypes as ct
import math
import numpy as np
from functools import lru_cache
from pathlib import Path
from scipy.interpolate import CubicSpline
from scipy.special import jv, k0, k1
from typing import NamedTuple

from generator.events.phase_space import transverse_pair
from generator.hard.models import MGBW
from generator.kernels.coordinate import ANGLE_INTERVALS, BASE, CACHE_NAME, MAX_MODE, directory
from generator.kernels.inclusive import adjoint, fundamental, panels, rule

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
    from generator.kernels.coordinate import directory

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


CUTS = (72, 180, 252, 288, 312, MAX_MODE)


CONVERGENCE = 0.005


PROJECTION_FIELDS = 15


class Projection(NamedTuple):
    """Finite integral at each cutoff and the directly evaluated differences."""

    values: np.ndarray
    omitted: np.ndarray
    spacing_and_support: np.ndarray
    middle: np.ndarray
    dps_change: np.ndarray
    dps_refined: np.ndarray


@lru_cache(maxsize=2)
def native(cache):
    lib = ct.CDLL(str(cache / "projection.so"))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.h_project_modes.argtypes = [ct.c_int, ptr, ptr, ct.c_int, ct.c_int, ptr, ptr, ptr]
    lib.h_project_modes.restype = None
    lib.h_bessel_factors.argtypes = [ct.c_int, ptr, ct.c_int, ptr]
    lib.h_bessel_factors.restype = None
    lib.h_finite_companion.argtypes = [ct.c_double] * 4 + [ct.c_int, ptr, ptr, ptr, ct.c_int, ptr, ptr, ptr]
    lib.h_finite_companion.restype = ct.c_double
    return lib


def effective_cap(z):
    return min(MAX_MODE, math.ceil(z + 36 + 8 * math.cbrt(z))) if z > 0 else 0


def kernel_recipe():
    cache = directory() / CACHE_NAME
    for name in ("geometry.npz", "coefficients.npy", "projection.so"):
        if not (cache / name).is_file():
            raise FileNotFoundError(f"Run build-kernels --part h: missing {cache / name}")
    with np.load(cache / "geometry.npz", allow_pickle=False) as data:
        return str(data["recipe"])


def radial_nodes(axis, recoil, order):
    parts = np.maximum(1, np.ceil(recoil * np.diff(axis) / np.pi).astype(int))
    edges = [np.linspace(a, b, n+1)[:-1] for a, b, n in zip(axis[:-1], axis[1:], parts, strict=True)]
    return panels(np.concatenate([*edges, axis[-1:]]), order)


@lru_cache(maxsize=512)
def angle_nodes(phi, order):
    edges = [0., math.tau]
    for angle in (math.pi, phi):
        edges.extend((angle + x) % math.tau for x in (-.6, -.18, -.05, 0., .05, .18, .6))
    theta, w = panels(edges, order)
    return np.cos(theta), np.sin(theta), w / math.tau


class CoordinateMesh:
    def __init__(self, path):
        with np.load(path / "geometry.npz", allow_pickle=False) as data:
            self.d, self.r = data["d"], data["r"]
            self.d_prior, self.r_prior = data["d_prior"], data["r_prior"]
            self.split_scale = float(data["split_scale"])
            self.recipe = str(data["recipe"])
            self.exterior = data["exterior"]
            self.exterior_from = data["exterior_from"]
        self.prior_d = nested_indices(self.d_prior, self.d)
        self.prior_r = nested_indices(self.r_prior, self.r)
        self.basis = CubicSpline(self.d, np.eye(len(self.d)), axis=0)
        self.basis_prior = CubicSpline(self.d_prior, np.eye(len(self.d_prior)), axis=0)
        self.coefficients = np.load(path / "coefficients.npy", mmap_mode="r", allow_pickle=False).reshape(
            MAX_MODE + 1, len(self.d), len(self.r))
        self.exterior_d, self.exterior_r = np.divmod(self.exterior, len(self.r))

    def profiles(self, momentum, recoil, cap, order, factors):
        wd = hankel_weights(self.d, momentum, cap, self.basis, factors=factors)
        values = self.coefficients[:cap+1]
        radial = np.einsum("md,mdr->rm", wd, values, optimize=True)
        low = min(BASE, cap) + 1
        wd_prior = hankel_weights(self.d_prior, momentum, low - 1, self.basis_prior, factors=factors)
        # Spacing diagnostics use the low modes on common reference knots.
        difference = wd[:low].copy()
        difference[:, self.prior_d] -= wd_prior
        d_step = np.einsum("md,mdr->rm", difference, values[:low], optimize=True)
        nodes, weights = radial_nodes(self.r, recoil, order)
        center = CubicSpline(self.r, radial, axis=0)(nodes)
        samples = np.zeros((*center.shape, 4))
        samples[..., 0] = center
        samples[:, :low, 1] = CubicSpline(self.r, d_step, axis=0)(nodes)
        r_prior = CubicSpline(self.r_prior, radial[self.prior_r, :low], axis=0)(nodes)
        samples[:, :low, 2] = center[:, :low] - r_prior
        if cap > BASE and len(self.exterior):
            modes = np.arange(low, cap + 1)[:, None]
            exterior = np.where(modes >= self.exterior_from,
                                values[low:, self.exterior_d, self.exterior_r], 0)
            exterior *= wd[low:, self.exterior_d]
            profile = np.zeros((len(self.r), cap + 1 - low))
            np.add.at(profile, self.exterior_r, exterior.T)
            samples[:, low:, 3] = CubicSpline(self.r, profile, axis=0)(nodes)
        samples *= (nodes * weights)[:, None, None]
        return nodes, samples


@lru_cache(maxsize=2)
def mesh(cache):
    return CoordinateMesh(cache)


class HighFourPoint:
    def __init__(self, config, cache=None):
        self.cache = Path(cache) if cache is not None else directory() / CACHE_NAME
        self.spatial = mesh(self.cache)
        self.library = native(self.cache)
        self.dipole = MGBW(config["target"])
        self.mu0 = config["hard"]["mu0_GeV"]
        self.relative = min(CONVERGENCE, config["numerics"]["event_relative"])

    def companion(self, p, q, mu, beta, angles, qx, qy, order):
        split = self.spatial.split_scale
        result = np.empty(len(angles))
        boundary = 42. / split
        for momenta in np.unique(q):
            edges = [0., .0002, .002, .02, .1, .5, 1., 2., 4., 8., 14., 22., boundary, mu]
            for magnitude in (p, momenta):
                edges.extend(magnitude + z for z in (-2., -1., -.3, 0., .3, 1., 2.)
                             if 0 < magnitude + z < boundary)
            n, weights = panels([x for x in edges if x <= boundary], order)
            radial = weights / (math.pi * n)
            form = split * n * k1(split * n)
            for j in np.flatnonzero(q == momenta):
                c, s, w = angle_nodes(float(angles[j]), order)
                result[j] = self.library.h_finite_companion(
                    p, qx[j], qy[j], mu, len(n), n, radial, form, len(c), c, s, w,
                )
        return result * (2 * math.pi**2 / beta**2)

    def bessel_factors(self, arguments, modes):
        result = np.empty((len(arguments), modes + 1))
        self.library.h_bessel_factors(len(arguments), arguments, modes, result)
        return result.T

    def project(self, p, q, phi, x, *, order=9, dps_fine=False):
        beta = float(self.dipole.beta(x))
        scale = math.sqrt(beta)
        coordinates = [transverse_pair(p, b, a) for b, a in zip(q, phi, strict=True)]
        angles = np.array([a for a, _, _ in coordinates])
        xy = np.array([v for _, _, v in coordinates])
        qx, qy = np.ascontiguousarray(xy.T / scale)
        ps = p / scale
        k = np.hypot(ps + qx, qy)
        cap = min(effective_cap(ps * self.spatial.d[-1]), effective_cap(float(k.max()) * self.spatial.r[-1]))
        phase = np.cos((np.arctan2(qy, ps + qx)[:, None] + math.pi) * np.arange(cap+1))
        phase /= 4 * math.pi**2 * beta**2
        phase[:, 1:] *= 2
        nodes, samples = self.spatial.profiles(ps, float(k.max()), cap, order, self.bessel_factors)
        result = np.empty((len(k), PROJECTION_FIELDS))
        self.library.h_project_modes(len(k), k, phase, cap, len(nodes), nodes, samples, result)
        q_scaled, mu = q / scale, self.mu0 / scale
        coarse = self.companion(ps, q_scaled, mu, beta, angles, qx, qy, 20)
        companion = self.companion(ps, q_scaled, mu, beta, angles, qx, qy, 32)
        change = companion - coarse
        refine = abs(change) > self.relative * abs(result[:, 5] + companion)
        if dps_fine:
            refine.fill(True)
        if np.any(refine):
            fine = self.companion(ps, q_scaled[refine], mu, beta, angles[refine], qx[refine], qy[refine], 64)
            change[refine] = fine - companion[refine]
            companion[refine] = fine
        return Projection(result[:, :6] + companion[:, None], result[:, 6:11],
                          result[:, 11:14], result[:, 14], change, refine)

    def batch(self, p, q, phi, x):
        projected = self.project(p, q, phi, x)
        values = projected.values
        final = values[:, -1]
        errors = np.maximum.reduce((np.max(abs(projected.spacing_and_support), axis=1),
                                    abs(projected.dps_change), abs(final-values[:, -3]),
                                    abs(final-values[:, -2])))
        # Use the first cutoff within the strict build error for the sum of all
        # measured terms left out. This also detects cancellation between bands.
        possible = projected.omitted <= self.relative * abs(final[:, None])
        level = np.argmax(np.column_stack((possible, np.ones(len(final), dtype=bool))), axis=1)
        row = np.arange(len(final))
        result = values[row, level]
        errors = np.maximum(errors, np.column_stack((projected.omitted, np.zeros(len(final))))[row, level])
        if not np.isfinite(result).all() or not np.isfinite(errors).all():
            raise ArithmeticError("Nonfinite sparse H projection")
        return result, errors, level, projected.dps_refined

    def evaluate(self, coords):
        p, q, phi, x = coords
        values, errors, level, refined = self.batch(p, np.array([q]), np.array([phi]), x)
        value, error = float(values[0]), float(errors[0])
        return W4Estimate(value, error, f"m{CUTS[level[0]]}", 64 if refined[0] else 32,
                          error <= self.relative * abs(value))
