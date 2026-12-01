"""Cartesian proposals restricted to the configured hard-parton pT window."""

import math

import mpmath as mp
import numpy as np

from ..runtime import root_s, settings
from . import born, geometry
from .densities import angles, tn
from .proposal_components import normdraw
from .proposal_d import PRIOR, angle_draw


def uniform(rng, size, low, high):
    return low + (high - low) * geometry.open_unit(rng, size)


def normal_mixture(rng, size, low, high, mean, width, broad_fraction):
    broad = geometry.open_unit(rng, size) < broad_fraction
    flat = uniform(rng, size, low, high)
    focused = normdraw(rng, size, low, high, mean, width)
    return np.where(broad, flat, focused), broad


def mixture_density(x, low, high, mean, width, broad_fraction):
    if not low < x < high:
        return mp.mpf(0)
    fraction = mp.mpf(str(broad_fraction))
    return fraction / (high - low) + (1 - fraction) * tn(
        x, low, high, mp.mpf(str(mean)), mp.mpf(str(width))
    )


def born_variables(rng, size):
    low, high = settings()["sampling"]["hard_pt_GeV"]
    p = np.exp(uniform(rng, size, math.log(low), math.log(min(high, born.maximum()))))
    shape = born.shape()
    y, broad = normal_mixture(rng, size, *born.limits(p), shape["rapidity_mean"],
                              shape["rapidity_width"], shape["rapidity_uniform_fraction"])
    return dict(pT=p, y=y, overall_phi=uniform(rng, size, 0, 2 * math.pi),
                radial_component=np.zeros(size, dtype=int), rapidity_broad=broad)


def born_density(p, y):
    low, high = map(mp.mpf, settings()["sampling"]["hard_pt_GeV"])
    p, y = mp.mpf(float(p)), mp.mpf(float(y))
    energy, x0 = mp.mpf(root_s()), mp.mpf(str(settings()["target"]["gbw"]["x_start"]))
    high = min(high, energy * mp.sqrt(x0))
    if not low < p < high:
        return mp.mpf(0)
    shape = born.shape()
    rapidity = mixture_density(y, mp.log(p / (energy * x0)), mp.log(energy / p),
                               shape["rapidity_mean"], shape["rapidity_width"],
                               shape["rapidity_uniform_fraction"])
    return rapidity / (2 * mp.pi * p**2 * mp.log(high / low))


def pair_variables(rng, size, windows=None, *, radial_flat=0.4):
    if windows is None:
        windows = (settings()["sampling"]["hard_pt_GeV"],) * 2
    (p_low, p_high), (q_low, q_high) = windows
    x0 = settings()["target"]["gbw"]["x_start"]
    energy = root_s()
    maximum_sum = energy * math.sqrt(x0)
    log_p = uniform(rng, size, math.log(p_low), math.log(min(p_high, maximum_sum - q_low)))
    p = np.exp(log_p)
    # Scalar log reproduces the original window sampler whenever the full window fits.
    log_q_max = math.log(q_high) if p_high + q_high <= maximum_sum else np.log(
        np.minimum(q_high, maximum_sum - p))
    if radial_flat == 1:
        log_q = uniform(rng, size, math.log(q_low), log_q_max)
        broad = np.ones(size, dtype=bool)
    else:
        log_q, broad = normal_mixture(rng, size, math.log(q_low), log_q_max, log_p, .05, radial_flat)
    q = np.exp(log_q)
    max_gap = np.arccosh((energy**2 * x0 - p**2 - q**2) / (2 * p * q))
    gap, _ = normal_mixture(rng, size, -max_gap, max_gap, 0., 1.8, .4)
    log_plus = np.logaddexp(np.log(p) + gap / 2, np.log(q) - gap / 2)
    log_minus = np.logaddexp(np.log(p) - gap / 2, np.log(q) + gap / 2)
    mean, _ = normal_mixture(rng, size, log_minus - math.log(energy * x0),
                             math.log(energy) - log_plus, 2.8, 1., .3)
    return dict(pT1=p, pT2=q, y1=mean + gap / 2, y2=mean - gap / 2,
                delta_phi_qg=angle_draw(rng, p, q, PRIOR),
                overall_phi=uniform(rng, size, 0, 2 * math.pi),
                selected_proposal=np.where(broad, "window_radial_flat", "window_radial_balanced"))


def pair_density(variables, windows=None, *, radial_flat=0.4):
    p, q, y1, y2, phi = (mp.mpf(float(variables[key])) for key in geometry.FIELDS)
    if windows is None:
        windows = (settings()["sampling"]["hard_pt_GeV"],) * 2
    (p_low, p_high), (q_low, q_high) = [tuple(map(mp.mpf, axis)) for axis in windows]
    energy, x0 = mp.mpf(root_s()), mp.mpf(str(settings()["target"]["gbw"]["x_start"]))
    maximum_sum = energy * mp.sqrt(x0)
    p_max, q_max = min(p_high, maximum_sum - q_low), min(q_high, maximum_sum - p)
    if not (p_low < p < p_max and q_low < q < q_max and geometry.LO <= phi < geometry.LO + geometry.TAU):
        return mp.mpf(0)
    gap, mean = y1 - y2, (y1 + y2) / 2
    max_gap = mp.acosh((energy**2 * x0 - p**2 - q**2) / (2 * p * q))
    plus = p * mp.exp(gap / 2) + q * mp.exp(-gap / 2)
    minus = p * mp.exp(-gap / 2) + q * mp.exp(gap / 2)
    flat = mp.mpf(str(radial_flat))
    radial = flat / mp.log(q_max / q_low)
    if radial_flat != 1:
        radial += (1 - flat) * tn(mp.log(q), mp.log(q_low), mp.log(q_max), mp.log(p), mp.mpf(".05"))
    gap_pdf = mixture_density(gap, -max_gap, max_gap, 0., 1.8, .4)
    mean_pdf = mixture_density(mean, mp.log(minus / (energy * x0)), mp.log(energy / plus), 2.8, 1., .3)
    angle = mp.fsum(mp.mpf(str(w)) * v for w, v in zip(PRIOR, angles(phi, p, q)))
    return radial * gap_pdf * mean_pdf * angle / (mp.log(p_max / p_low) * 2 * mp.pi * p**2 * q**2)
