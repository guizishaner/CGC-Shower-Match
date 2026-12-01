"""Frozen A/B/C normalized proposals; densities use dy1 d2p1 dy2 d2p2.

Vectorized double arithmetic is for the cheap sampling checks. Saved physics
draws have independently evaluated 110-digit full mixture densities.
"""

from ..runtime import root_s, settings
from pathlib import Path
import importlib.util
import math
import sys
import numpy as np
import mpmath as mp
from scipy.special import ndtr, ndtri, log_ndtr, logsumexp, i0e
from scipy.stats import truncnorm

HERE = Path(__file__).resolve().parent
TAU = 2 * np.pi
LO = -np.pi / 2


def edges():
    return np.array([0.0, 1.0, 2.0, 4.0, 8.0, 16.0, root_s()])


CHANNELS = (
    dict(name="complete", weight=0.2, focus=False, angle="uniform"),
    dict(
        name="inclusive",
        weight=0.25,
        focus=True,
        median=1.5,
        width=0.9,
        ratio=0.65,
        ratio_width=1.1,
        angle="uniform",
    ),
    dict(
        name="balanced_away",
        weight=0.25,
        focus=True,
        median=2.0,
        width=0.8,
        balanced=True,
        sigma=0.6,
        angle="away",
    ),
    dict(
        name="near",
        weight=0.15,
        focus=True,
        median=2.0,
        width=0.9,
        ratio=1.0,
        ratio_width=0.7,
        angle="near",
    ),
    dict(
        name="hard_away",
        weight=0.15,
        focus=True,
        median=7.0,
        width=0.9,
        ratio=1.0,
        ratio_width=0.5,
        angle="away",
    ),
)
FOCUS = [CHANNELS[2], CHANNELS[4]]


def unit(rng, n):
    return np.clip(rng.random(n), np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0))


def bounds(p, y, q=None):
    x, a = p * np.exp(y) / root_s(), p * np.exp(-y) / root_s()
    if q is None:
        return root_s() * np.sqrt((1 - x) * (1 - a))
    return np.log(q / (root_s() * (1 - a))), np.log(root_s() * (1 - x) / q)


def normdraw(rng, n, lo, hi, mean, sd):
    a, b = (lo - mean) / sd, (hi - mean) / sd
    return mean + sd * truncnorm.ppf(unit(rng, n), a, b)


def logmass(a, b):
    a, b = np.broadcast_arrays(a, b)
    # Use the opposite tail when both standardized endpoints are positive.
    aa, bb = np.where(a > 0, -b, a), np.where(a > 0, -a, b)
    x, y = log_ndtr(aa), log_ndtr(bb)
    with np.errstate(divide="ignore", invalid="ignore"):
        return y + np.log(-np.expm1(x - y))


def normlog(value, lo, hi, mean, sd):
    return (
        -0.5 * ((value - mean) / sd) ** 2
        - np.log(sd * np.sqrt(TAU))
        - logmass((lo - mean) / sd, (hi - mean) / sd)
    )


def radial(rng, n, maximum, focus, median=1.0, width=1.0, scale=2.0):
    if focus:
        return np.exp(normdraw(rng, n, -np.inf, np.log(maximum), np.log(median), width))
    u = unit(rng, n)
    return scale * maximum * u / (scale + maximum * (1 - u))


def radiallog(p, maximum, focus, median=1.0, width=1.0, scale=2.0):
    if focus:
        return normlog(np.log(p), -np.inf, np.log(maximum), np.log(median), width) - np.log(p)
    return np.log(scale) - 2 * np.log(p + scale) + np.log1p(scale / maximum)


def wrap(phi):
    return (phi - LO) % TAU + LO


def kappas(p, q):
    return [1 / np.clip(a / np.sqrt(p * q), np.pi / 180, np.pi / 2) ** 2 for a in (0.5, 2.0)]


def vmlog(phi, mu, k):
    # exp(k) I0e(k) avoids overflow even at the narrowest proposal width.
    return k * (np.cos(phi - mu) - 1) - np.log(TAU) - np.log(i0e(k))


def anglelog(phi, c, p, q):
    mode = c.get("angle", "uniform")
    if mode == "uniform":
        return np.zeros_like(p) - np.log(TAU)
    return vmlog(
        phi,
        np.pi if mode == "away" else 0.0,
        np.minimum(256.0, 2 * p * q) if mode == "away" else 8.0,
    )


def newanglelog(phi, p, q):
    k1, k2 = kappas(p, q)
    return logsumexp(
        np.array(
            [
                np.zeros_like(p) + np.log(0.1 / TAU),
                np.log(0.1) + vmlog(phi, 0, 8),
                np.log(0.4) + vmlog(phi, np.pi, k1),
                np.log(0.4) + vmlog(phi, np.pi, k2),
            ]
        ),
        axis=0,
    )


def ordinary(rng, n, c):
    p = radial(rng, n, root_s(), c["focus"], c.get("median", 1.0), c.get("width", 1.0))
    limit = np.log(root_s() / p)
    y = (
        normdraw(rng, n, -limit, limit, 4.5, 2.0)
        if c["focus"]
        else -limit + 2 * limit * unit(rng, n)
    )
    top = bounds(p, y)
    q = (
        normdraw(rng, n, 0.0, top, p, c["sigma"])
        if c.get("balanced")
        else radial(rng, n, top, c["focus"], c.get("ratio", 1.0) * p, c.get("ratio_width", 1.0))
    )
    lo, hi = bounds(p, y, q)
    t = normdraw(rng, n, lo, hi, 4.5, 2.0) if c["focus"] else lo + (hi - lo) * unit(rng, n)
    return p, q, y, t


def ordinarylog(p, q, y, t, c):
    limit = np.log(root_s() / p)
    value = radiallog(p, root_s(), c["focus"], c.get("median", 1.0), c.get("width", 1.0))
    value += normlog(y, -limit, limit, 4.5, 2.0) if c["focus"] else -np.log(2 * limit)
    top = bounds(p, y)
    value += (
        normlog(q, 0.0, top, p, c["sigma"])
        if c.get("balanced")
        else radiallog(q, top, c["focus"], c.get("ratio", 1.0) * p, c.get("ratio_width", 1.0))
    )
    lo, hi = bounds(p, y, q)
    value += normlog(t, lo, hi, 4.5, 2.0) if c["focus"] else -np.log(hi - lo)
    return value


def collinearlog(p, q, y, t, phi):
    z = 1 / (1 + q * np.exp(t - y) / p)
    x, a = p * np.exp(y) / root_s(), p * np.exp(-y) / root_s()
    centre = (1 - z) * p
    radius = np.sqrt(root_s() * root_s() * x * z * (1 - z) * (1 - a))
    core = np.minimum(settings()["sampling"]["collinear_core_radius_GeV"], radius - centre)
    rho = np.hypot((1 - z) * p - z * q * np.cos(phi), z * q * np.sin(phi))
    good = (z > np.maximum(x, a)) & (z < 1) & (core > 0) & (rho > 0) & (rho < core)
    with np.errstate(divide="ignore", invalid="ignore"):
        first = radiallog(p, root_s(), False) - np.log(2 * np.log(root_s() / p))
        ans = (
            first
            - 2 * np.log(TAU)
            - np.log(1 - np.maximum(x, a))
            - np.log(core)
            + 3 * np.log(z)
            + np.log1p(-z)
            - np.log(p * rho)
        )
    return np.where(good, ans, -np.inf)


def stratified(rng, n):
    j = rng.integers(0, 6, n)
    lo, hi = edges()[j], edges()[j + 1]
    a, b = 1 / (lo + 2), 1 / (hi + 2)
    p = 1 / (a - unit(rng, n) * (a - b)) - 2
    limit = np.log(root_s() / p)
    y = normdraw(rng, n, -limit, limit, 4.5, 2.0)
    top = bounds(p, y)
    balanced = unit(rng, n) < 0.5
    q = np.empty(n)
    q[balanced] = normdraw(rng, int(balanced.sum()), 0.0, top[balanced], p[balanced], 0.6)
    other = ~balanced
    q[other] = radial(rng, int(other.sum()), top[other], True, 0.7 * p[other], 1.1)
    lo2, hi2 = bounds(p, y, q)
    t = normdraw(rng, n, lo2, hi2, 4.5, 2.0)
    return p, q, y, t


def stratifiedlog(p, q, y, t):
    j = np.clip(np.searchsorted(edges(), p, side="right") - 1, 0, 5)
    a, b = 1 / (edges()[j] + 2), 1 / (edges()[j + 1] + 2)
    value = -np.log(6) - 2 * np.log(p + 2) - np.log(a - b)
    limit = np.log(root_s() / p)
    value += normlog(y, -limit, limit, 4.5, 2.0)
    top = bounds(p, y)
    value += logsumexp(
        np.array(
            [
                np.log(0.5) + normlog(q, 0.0, top, p, 0.6),
                np.log(0.5) + radiallog(q, top, True, 0.7 * p, 1.1),
            ]
        ),
        axis=0,
    )
    lo, hi = bounds(p, y, q)
    return value + normlog(t, lo, hi, 4.5, 2.0)


def full_logdensity(v):
    p, q, y, t, phi = [np.asarray(v[k]) for k in ["pT1", "pT2", "y1", "y2", "delta_phi_qg"]]
    full = [
        np.log(0.8 * c["weight"]) + ordinarylog(p, q, y, t, c) + anglelog(phi, c, p, q)
        for c in CHANNELS
    ]
    # collinearlog already uses the original six-dimensional measure. Put it
    # into the same coordinate measure as the ordinary terms before summing.
    full.append(np.log(0.2) + collinearlog(p, q, y, t, phi) + np.log(TAU * p * q))
    return logsumexp(np.array(full), axis=0) - np.log(TAU * p * q)


def logdensity(arm, v):
    p, q, y, t, phi = [np.asarray(v[k]) for k in ["pT1", "pT2", "y1", "y2", "delta_phi_qg"]]
    original = full_logdensity(v) + np.log(TAU * p * q)
    marginal = (
        logsumexp(np.array([np.log(0.5) + ordinarylog(p, q, y, t, c) for c in FOCUS]), axis=0)
        if arm != "C"
        else stratifiedlog(p, q, y, t)
    )
    angular = (
        np.where(
            (phi >= np.deg2rad(165)) & (phi < np.deg2rad(195)), -np.log(np.deg2rad(30)), -np.inf
        )
        if arm == "A"
        else newanglelog(phi, p, q)
    )
    return logsumexp(
        np.array([np.log(0.2) + original, np.log(0.8) + marginal + angular]), axis=0
    ) - np.log(TAU * p * q)


def variables(rng, arm, n):
    p, q, y, t, phi = [np.empty(n) for _ in range(5)]
    labels = np.empty(n, dtype="U40")
    outer = unit(rng, n) < 0.2
    # Original full-domain generator: 80% ordinary channels plus 20% local |P| branch.
    col = outer & (unit(rng, n) < 0.2)
    selected = rng.choice(5, n, p=[c["weight"] for c in CHANNELS])
    for j, c in enumerate(CHANNELS):
        use = outer & ~col & (selected == j)
        m = int(use.sum())
        if not m:
            continue
        p[use], q[use], y[use], t[use] = ordinary(rng, m, c)
        mode = c["angle"]
        phi[use] = (
            LO + TAU * unit(rng, m)
            if mode == "uniform"
            else wrap(
                rng.vonmises(
                    np.pi if mode == "away" else 0.0,
                    np.minimum(256.0, 2 * p[use] * q[use]) if mode == "away" else 8.0,
                    m,
                )
            )
        )
        labels[use] = "full_" + c["name"]
    m = int(col.sum())
    if m:
        pp = radial(rng, m, root_s(), False)
        lim = np.log(root_s() / pp)
        yy = -lim + 2 * lim * unit(rng, m)
        x, a = pp * np.exp(yy) / root_s(), pp * np.exp(-yy) / root_s()
        lower = np.maximum(x, a)
        z = lower + (1 - lower) * unit(rng, m)
        centre = (1 - z) * pp
        radius = np.sqrt(root_s() * root_s() * x * z * (1 - z) * (1 - a))
        core = np.minimum(settings()["sampling"]["collinear_core_radius_GeV"], radius - centre)
        r = core * unit(rng, m)
        theta = TAU * unit(rng, m)
        gx = ((1 - z) * pp - r * np.cos(theta)) / z
        gy = -r * np.sin(theta) / z
        qq = np.hypot(gx, gy)
        p[col], q[col], y[col], t[col] = pp, qq, yy, np.log(pp * np.exp(yy) * (1 - z) / (z * qq))
        phi[col] = wrap(np.arctan2(gy, gx))
        labels[col] = "full_collinear"
    focus = ~outer
    if arm == "C":
        m = int(focus.sum())
        p[focus], q[focus], y[focus], t[focus] = stratified(rng, m)
        labels[focus] = "stratified"
    else:
        choose = unit(rng, n) < 0.5
        for j, c in enumerate(FOCUS):
            use = focus & (choose if j == 0 else ~choose)
            m = int(use.sum())
            if m:
                p[use], q[use], y[use], t[use] = ordinary(rng, m, c)
                labels[use] = c["name"]
    m = int(focus.sum())
    if arm == "A":
        phi[focus] = np.deg2rad(165) + np.deg2rad(30) * unit(rng, m)
    else:
        select = rng.choice(4, m, p=[0.1, 0.1, 0.4, 0.4])
        ang = np.empty(m)
        pf, qf = p[focus], q[focus]
        k1, k2 = kappas(pf, qf)
        for j in range(4):
            use = select == j
            size = int(use.sum())
            ang[use] = (
                LO + TAU * unit(rng, size)
                if j == 0
                else wrap(
                    rng.vonmises(
                        0.0 if j == 1 else np.pi,
                        8.0 if j == 1 else (k1 if j == 2 else k2)[use],
                        size,
                    )
                )
            )
        phi[focus] = ang
    return dict(
        pT1=p,
        pT2=q,
        y1=y,
        y2=t,
        delta_phi_qg=phi,
        overall_phi=TAU * unit(rng, n),
        selected_proposal=labels,
    )
