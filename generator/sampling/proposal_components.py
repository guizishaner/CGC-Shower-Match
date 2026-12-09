"""Truncated-normal and azimuthal sampling for finite hard windows."""

import math

import numpy as np
from scipy.stats import truncnorm

from . import geometry as G

TAU = 2 * np.pi
LO = -np.pi / 2
PRIOR = np.array([0.25, 0.15, 0.30, 0.30])


def unit(rng, n):
    return np.clip(rng.random(n), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))


def normdraw(rng, n, lo, hi, mean, sd):
    a, b = (lo - mean) / sd, (hi - mean) / sd
    return mean + sd * truncnorm.ppf(unit(rng, n), a, b)


def wrap(phi):
    return (phi - LO) % TAU + LO


def kappas(p, q):
    return [1 / np.clip(a / np.sqrt(p * q), np.pi / 180, np.pi / 2) ** 2 for a in (0.5, 2.0)]


def angle_draw(rng, p, q, weights):
    n = len(p)
    weights = np.broadcast_to(weights, (n, 4))
    select = (G.open_unit(rng, n)[:, None] >= np.cumsum(weights, axis=-1)).sum(axis=-1)
    assert np.all(select < 4)
    phi = np.empty(n)
    k1, k2 = kappas(p, q)
    for j in range(4):
        mask = select == j
        size = int(mask.sum())
        phi[mask] = (
            G.LO + G.TAU * G.open_unit(rng, size)
            if j == 0
            else wrap(
                rng.vonmises(
                    0.0 if j == 1 else math.pi,
                    8.0 if j == 1 else (k1 if j == 2 else k2)[mask],
                    size,
                )
            )
        )
    return phi
