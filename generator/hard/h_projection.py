"""Integrate the shared sparse H coordinate kernel and the finite DPS companion."""

import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import k1

from ..inputs.dipole import MGBW
from .coordinate_cache import directory
from .h_coordinates import BASE, CACHE_NAME, MAX_MODE
from .k1_accuracy import W4Estimate, nested_indices
from .k1_four_point import hankel_weights, panels
from .table_coefficients import transverse_pair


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
