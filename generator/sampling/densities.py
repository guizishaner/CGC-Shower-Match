"""Arbitrary-precision truncated-normal and azimuthal densities."""

import math

import mpmath as mp


def M(x):
    return mp.mpf(float(x)) if hasattr(x, "item") else mp.mpf(x)


def normal_mass(a, b):
    if not a < b:
        return mp.mpf(0)
    root = mp.sqrt(2)
    if a > 0:
        return (mp.erfc(a / root) - mp.erfc(b / root)) / 2
    if b < 0:
        return (mp.erfc(-b / root) - mp.erfc(-a / root)) / 2
    return (mp.erf(b / root) - mp.erf(a / root)) / 2


def tn(x, low, high, mean, sigma):
    if not low < x < high:
        return mp.mpf(0)
    a = (low - mean) / sigma
    b = (high - mean) / sigma
    return mp.exp(-(((x - mean) / sigma) ** 2) / 2) / (
        sigma * mp.sqrt(2 * mp.pi) * normal_mass(a, b)
    )


def vm(phi, mean, kappa):
    return mp.exp(kappa * mp.cos(phi - mean)) / (2 * mp.pi * mp.besseli(0, kappa))


def angles(phi, p, q):
    lo = M(math.pi / 180)
    hi = M(math.pi / 2)
    sigmas = [min(hi, max(lo, a / mp.sqrt(p * q))) for a in [mp.mpf(".5"), mp.mpf(2)]]
    return [
        1 / (2 * mp.pi),
        vm(phi, 0, 8),
        vm(phi, mp.pi, 1 / sigmas[0] ** 2),
        vm(phi, mp.pi, 1 / sigmas[1] ** 2),
    ]
