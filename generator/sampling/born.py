"""A normalized full-support one-body proposal, with an independent MP density.

No measured-hadron cuts enter the proposal. The physical Born X0 boundary
is mapped exactly; the H proposal remains the previously validated D model.
"""

from pathlib import Path
import importlib.util
import math
import mpmath as mp
import numpy as np
from scipy.special import logsumexp

from ..runtime import settings, root_s


def shape():
    return settings()["sampling"]["born"]


def maximum():
    return root_s() * math.sqrt(settings()["target"]["gbw"]["x_start"])


from . import proposal_components as L


def open_unit(rng, n):
    values = rng.random(n)
    if not np.all((values > 0) & (values < 1)):
        raise ArithmeticError("RNG endpoint retained as numerical refusal")
    return values


def limits(p):
    p = np.asarray(p, dtype=float)
    return np.log(p / (root_s() * settings()["target"]["gbw"]["x_start"])), np.log(root_s() / p)


def radial_logs(p):
    p = np.asarray(p, dtype=float)
    return np.stack(
        [
            L.radiallog(p, maximum(), False),
            math.log(2) + np.log(p) - p * p - math.log(-math.expm1(-maximum() ** 2)),
            L.radiallog(
                p,
                maximum(),
                True,
                shape()["radial_medians_GeV"][0],
                shape()["radial_log_widths"][0],
            ),
            L.radiallog(
                p,
                maximum(),
                True,
                shape()["radial_medians_GeV"][1],
                shape()["radial_log_widths"][1],
            ),
        ],
        axis=-1,
    )


def logdensity(p, y):
    p, y = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
    low, high = limits(p)
    radial = logsumexp(np.log(np.array(shape()["radial_weights"])) + radial_logs(p), axis=-1)
    longitudinal = np.logaddexp(
        math.log(shape()["rapidity_uniform_fraction"]) - np.log(high - low),
        math.log1p(-shape()["rapidity_uniform_fraction"])
        + L.normlog(y, low, high, shape()["rapidity_mean"], shape()["rapidity_width"]),
    )
    inside = (p > 0) & (p < maximum()) & (y > low) & (y < high)
    return np.where(inside, radial + longitudinal - math.log(2 * math.pi) - np.log(p), -np.inf)


def variables(rng, n):
    selected = rng.choice(4, n, p=np.array(shape()["radial_weights"]))
    p = np.empty(n)
    for c in range(4):
        mask = selected == c
        m = int(mask.sum())
        if not m:
            continue
        if c == 0:
            p[mask] = L.radial(rng, m, maximum(), False)
        elif c == 1:
            p[mask] = np.sqrt(-np.log1p(-open_unit(rng, m) * (-math.expm1(-maximum() ** 2))))
        else:
            p[mask] = L.radial(
                rng,
                m,
                maximum(),
                True,
                shape()["radial_medians_GeV"][c - 2],
                shape()["radial_log_widths"][c - 2],
            )
    low, high = limits(p)
    broad = open_unit(rng, n) < shape()["rapidity_uniform_fraction"]
    y = np.empty(n)
    y[broad] = low[broad] + (high[broad] - low[broad]) * open_unit(rng, int(broad.sum()))
    y[~broad] = L.normdraw(
        rng,
        int((~broad).sum()),
        low[~broad],
        high[~broad],
        shape()["rapidity_mean"],
        shape()["rapidity_width"],
    )
    phi = 2 * math.pi * open_unit(rng, n)
    assert np.all(np.isfinite(logdensity(p, y)))
    return dict(pT=p, y=y, overall_phi=phi, radial_component=selected, rapidity_broad=broad)


def density_mp(p, y, digits=110):
    """Direct normalized component densities; does not call vectorized code."""
    with mp.workdps(digits):
        p, y = mp.mpf(float(p)), mp.mpf(float(y))
        E = mp.mpf(str(root_s()))
        X0 = mp.mpf(str(settings()["target"]["gbw"]["x_start"]))
        M = E * mp.sqrt(X0)
        low = mp.log(p / (E * X0))
        high = mp.log(E / p)
        if not 0 < p < M or not low < y < high:
            return mp.mpf(0)
        normal_cdf = lambda x: mp.erfc(-x / mp.sqrt(2)) / 2
        radial = [
            mp.mpf(2) * (M + 2) / (M * (p + 2) ** 2),
            2 * p * mp.exp(-p * p) / (-mp.expm1(-M * M)),
        ]
        for median, width in zip(
            map(lambda v: mp.mpf(str(v)), shape()["radial_medians_GeV"]),
            map(lambda v: mp.mpf(str(v)), shape()["radial_log_widths"]),
        ):
            a = mp.log(M / median) / width
            z = mp.log(p / median) / width
            radial.append(mp.exp(-z * z / 2) / (p * width * mp.sqrt(2 * mp.pi) * normal_cdf(a)))
        r = mp.fsum(
            w * q for w, q in zip(map(lambda v: mp.mpf(str(v)), shape()["radial_weights"]), radial)
        )
        mean, width = map(
            lambda v: mp.mpf(str(v)), [shape()["rapidity_mean"], shape()["rapidity_width"]]
        )
        mass = normal_cdf((high - mean) / width) - normal_cdf((low - mean) / width)
        broad = mp.mpf(str(shape()["rapidity_uniform_fraction"]))
        gy = broad / (high - low) + (1 - broad) * mp.exp(-(((y - mean) / width) ** 2) / 2) / (
            width * mp.sqrt(2 * mp.pi) * mass
        )
        return r * gy / (2 * mp.pi * p)
