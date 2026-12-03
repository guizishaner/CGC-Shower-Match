"""Normalized Born and pair proposals, including finite windows."""

import json
import math
import mpmath as mp
import numpy as np
from pathlib import Path
from scipy.special import i0e, log_ndtr, logsumexp
from scipy.stats import truncnorm

from generator.config import root_s, settings
from generator.events.densities import angles, tn
from generator.events.phase_space import (
    FIELDS as GEOMETRY_FIELDS,
    LO as GEOMETRY_LO,
    TAU as GEOMETRY_TAU,
    arrays,
    bounds as geometry_bounds,
    from_unit,
    open_unit as geometry_open_unit,
    support as geometry_support,
    to_unit,
)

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


def components_logdensity(arm, v):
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


def components_variables(rng, arm, n):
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


def born_shape():
    return settings()["sampling"]["born"]


def maximum():
    return root_s() * math.sqrt(settings()["target"]["gbw"]["x_start"])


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
            radiallog(p, maximum(), False),
            math.log(2) + np.log(p) - p * p - math.log(-math.expm1(-maximum() ** 2)),
            radiallog(
                p,
                maximum(),
                True,
                born_shape()["radial_medians_GeV"][0],
                born_shape()["radial_log_widths"][0],
            ),
            radiallog(
                p,
                maximum(),
                True,
                born_shape()["radial_medians_GeV"][1],
                born_shape()["radial_log_widths"][1],
            ),
        ],
        axis=-1,
    )


def born_logdensity(p, y):
    p, y = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
    low, high = limits(p)
    radial = logsumexp(np.log(np.array(born_shape()["radial_weights"])) + radial_logs(p), axis=-1)
    longitudinal = np.logaddexp(
        math.log(born_shape()["rapidity_uniform_fraction"]) - np.log(high - low),
        math.log1p(-born_shape()["rapidity_uniform_fraction"])
        + normlog(y, low, high, born_shape()["rapidity_mean"], born_shape()["rapidity_width"]),
    )
    inside = (p > 0) & (p < maximum()) & (y > low) & (y < high)
    return np.where(inside, radial + longitudinal - math.log(2 * math.pi) - np.log(p), -np.inf)


def sample_born(rng, n):
    selected = rng.choice(4, n, p=np.array(born_shape()["radial_weights"]))
    p = np.empty(n)
    for c in range(4):
        mask = selected == c
        m = int(mask.sum())
        if not m:
            continue
        if c == 0:
            p[mask] = radial(rng, m, maximum(), False)
        elif c == 1:
            p[mask] = np.sqrt(-np.log1p(-open_unit(rng, m) * (-math.expm1(-maximum() ** 2))))
        else:
            p[mask] = radial(
                rng,
                m,
                maximum(),
                True,
                born_shape()["radial_medians_GeV"][c - 2],
                born_shape()["radial_log_widths"][c - 2],
            )
    low, high = limits(p)
    broad = open_unit(rng, n) < born_shape()["rapidity_uniform_fraction"]
    y = np.empty(n)
    y[broad] = low[broad] + (high[broad] - low[broad]) * open_unit(rng, int(broad.sum()))
    y[~broad] = normdraw(
        rng,
        int((~broad).sum()),
        low[~broad],
        high[~broad],
        born_shape()["rapidity_mean"],
        born_shape()["rapidity_width"],
    )
    phi = 2 * math.pi * open_unit(rng, n)
    assert np.all(np.isfinite(born_logdensity(p, y)))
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
            map(lambda v: mp.mpf(str(v)), born_shape()["radial_medians_GeV"]),
            map(lambda v: mp.mpf(str(v)), born_shape()["radial_log_widths"]),
        ):
            a = mp.log(M / median) / width
            z = mp.log(p / median) / width
            radial.append(mp.exp(-z * z / 2) / (p * width * mp.sqrt(2 * mp.pi) * normal_cdf(a)))
        r = mp.fsum(
            w * q for w, q in zip(map(lambda v: mp.mpf(str(v)), born_shape()["radial_weights"]), radial)
        )
        mean, width = map(
            lambda v: mp.mpf(str(v)), [born_shape()["rapidity_mean"], born_shape()["rapidity_width"]]
        )
        mass = normal_cdf((high - mean) / width) - normal_cdf((low - mean) / width)
        broad = mp.mpf(str(born_shape()["rapidity_uniform_fraction"]))
        gy = broad / (high - low) + (1 - broad) * mp.exp(-(((y - mean) / width) ** 2) / 2) / (
            width * mp.sqrt(2 * mp.pi) * mass
        )
        return r * gy / (2 * mp.pi * p)


PRIOR = np.array([0.25, 0.15, 0.30, 0.30])


def _grid_pdf(u, prob):
    prob = np.asarray(prob)
    n, m = prob.shape
    i = np.minimum(n - 1, (np.clip(u[..., 0], 0, 1) * n).astype(int))
    j = np.minimum(m - 1, (np.clip(u[..., 1], 0, 1) * m).astype(int))
    return prob[i, j] * n * m


def _draw_grid(rng, n, prob):
    prob = np.asarray(prob)
    rows, cols = prob.shape
    k = rng.choice(rows * cols, n, p=prob.ravel())
    z = geometry_open_unit(rng, (n, 2))
    return np.column_stack([(k // cols + z[:, 0]) / rows, (k % cols + z[:, 1]) / cols])


def angle_logs(phi, p, q):
    k1, k2 = kappas(p, q)
    return np.stack(
        [
            np.zeros_like(p) - math.log(GEOMETRY_TAU),
            vmlog(phi, 0.0, 8.0),
            vmlog(phi, math.pi, k1),
            vmlog(phi, math.pi, k2),
        ],
        axis=-1,
    )


def angle_draw(rng, p, q, weights):
    n = len(p)
    weights = np.broadcast_to(weights, (n, 4))
    select = (geometry_open_unit(rng, n)[:, None] >= np.cumsum(weights, axis=-1)).sum(axis=-1)
    assert np.all(select < 4)
    phi = np.empty(n)
    k1, k2 = kappas(p, q)
    for j in range(4):
        mask = select == j
        size = int(mask.sum())
        phi[mask] = (
            GEOMETRY_LO + GEOMETRY_TAU * geometry_open_unit(rng, size)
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


def draw_legacy_full(rng, n):
    p, q, y, t, phi = [np.empty(n) for _ in range(5)]
    labels = np.empty(n, dtype="U40")
    col = geometry_open_unit(rng, n) < 0.2
    selected = rng.choice(5, n, p=[c["weight"] for c in CHANNELS])
    for j, c in enumerate(CHANNELS):
        use = ~col & (selected == j)
        m = int(use.sum())
        if not m:
            continue
        p[use], q[use], y[use], t[use] = ordinary(rng, m, c)
        mode = c["angle"]
        phi[use] = (
            GEOMETRY_LO + GEOMETRY_TAU * geometry_open_unit(rng, m)
            if mode == "uniform"
            else wrap(
                rng.vonmises(
                    math.pi if mode == "away" else 0.0,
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
        yy = -lim + 2 * lim * geometry_open_unit(rng, m)
        x, a = pp * np.exp(yy) / root_s(), pp * np.exp(-yy) / root_s()
        lower = np.maximum(x, a)
        z = lower + (1 - lower) * geometry_open_unit(rng, m)
        centre = (1 - z) * pp
        radius = np.sqrt(root_s() ** 2 * x * z * (1 - z) * (1 - a))
        core = np.minimum(settings()["sampling"]["collinear_core_radius_GeV"], radius - centre)
        rr = core * geometry_open_unit(rng, m)
        theta = GEOMETRY_TAU * geometry_open_unit(rng, m)
        gx = ((1 - z) * pp - rr * np.cos(theta)) / z
        gy = -rr * np.sin(theta) / z
        qq = np.hypot(gx, gy)
        p[col], q[col], y[col], t[col] = pp, qq, yy, np.log(pp * np.exp(yy) * (1 - z) / (z * qq))
        phi[col] = wrap(np.arctan2(gy, gx))
        labels[col] = "full_collinear"
    return dict(
        pT1=p,
        pT2=q,
        y1=y,
        y2=t,
        delta_phi_qg=phi,
        overall_phi=GEOMETRY_TAU * geometry_open_unit(rng, n),
        selected_proposal=labels,
    )


class SamplerD:
    def __init__(self, model):
        self.model = (
            json.loads(Path(model).read_bytes()) if isinstance(model, (str, Path)) else model
        )
        assert self.model["schema"] in ["CGC_HARD_D_JOINT_V1", "CGC_HARD_D_JOINT_PROTECTED_V2"]
        self.mix = np.array(self.model["mixture"], float)
        self.pgrid = np.array(self.model["transverse_grid"], float)
        self.ygrid = np.array(self.model["rapidity_grid"], float)
        self.aw = np.array(self.model["angle_weights"], float)
        self.gap = self.model["gap"]
        self.protection = np.array(self.model.get("adaptive_mixture", [1.0, 0.0, 0.0, 0.0]), float)
        assert np.all(self.protection >= 0) and np.isclose(
            self.protection.sum(), 1, rtol=0, atol=1e-14
        )
        assert np.all(self.mix > 0) and np.isclose(self.mix.sum(), 1, rtol=0, atol=1e-14)
        for grid in [self.pgrid, self.ygrid]:
            assert np.all(grid > 0) and np.isclose(grid.sum(), 1, rtol=0, atol=1e-14)
        assert (
            self.aw.shape == (self.ygrid.shape[0], 4)
            and np.all(self.aw > 0)
            and np.allclose(self.aw.sum(axis=1), 1, rtol=0, atol=1e-14)
        )

    def _aw(self, u):
        return self.aw[
            np.minimum(len(self.aw) - 1, (np.clip(u[..., 2], 0, 1) * len(self.aw)).astype(int))
        ]

    def component_logs(self, v):
        p, q, y, t, phi = arrays(v)
        u, base, valid = to_unit(v)
        original = dict(zip(GEOMETRY_FIELDS, [p, q, y, t, phi]))
        extreme = valid & (np.minimum(p, q) < 1e-120)
        safe = {
            k: np.where(valid & ~extreme, original[k], 1.0 if k.startswith("pT") else 0.0)
            for k in GEOMETRY_FIELDS
        }
        pp, qq, yy, tt, ff = arrays(safe)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            full = full_logdensity(safe)
        # Ill-conditioned boundary densities are evaluated for the specified
        # source point in arbitrary precision; no veto or coordinate movement.
        refine = extreme | (
            valid
            & (
                ~np.isfinite(full)
                | (
                    (
                        1
                        - np.exp(
                            np.logaddexp(np.log(pp) + yy, np.log(qq) + tt) - math.log(root_s())
                        )
                    )
                    < 1e-9
                )
                | (
                    (
                        1
                        - np.exp(
                            np.logaddexp(np.log(pp) - yy, np.log(qq) - tt) - math.log(root_s())
                        )
                    )
                    < 1e-9
                )
            )
        )
        uu = np.where(np.isfinite(u), u, 0.5)
        aa = logsumexp(np.log(self._aw(uu)) + angle_logs(ff, pp, qq), axis=-1)
        adaptive = (
            base
            + np.log(_grid_pdf(uu[..., :2], self.pgrid))
            + np.log(_grid_pdf(uu[..., 2:4], self.ygrid))
            + aa
            + math.log(GEOMETRY_TAU)
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            adaptive = logsumexp(
                np.log(self.protection)
                + np.stack([adaptive, *[components_logdensity(arm, safe) for arm in "ABC"]], axis=-1),
                axis=-1,
            )
        d = yy - tt
        Y = (yy + tt) / 2
        dm, yl, span = geometry_bounds(pp, qq, d)
        g = self.gap
        lp = radiallog(pp, root_s(), True, g["p_median"], g["p_log_width"])
        lp += radiallog(qq, root_s() - pp, True, g["q_ratio"] * pp, g["q_log_width"])
        dl = np.stack(
            [
                np.zeros_like(pp) - np.log(2 * dm),
                normlog(d, -dm, dm, g["d_mean"], g["d_width"]),
                normlog(d, -dm, dm, -g["d_mean"], g["d_width"]),
            ],
            axis=-1,
        )
        lp += logsumexp(np.log(np.array(g["d_weights"])) + dl, axis=-1)
        lp += normlog(Y, yl, yl + span, g["Y_mean"], g["Y_width"])
        lp += (
            logsumexp(np.log(PRIOR) + angle_logs(ff, pp, qq), axis=-1)
            - math.log(GEOMETRY_TAU)
            - np.log(pp)
            - np.log(qq)
        )
        result = np.stack([full, adaptive, lp], axis=-1)
        refine |= valid & ((span < 1e-6) | ~np.all(np.isfinite(result), axis=-1))
        if np.any(refine):
            import mpmath as mp
            from generator.events.densities import components_mp

            result = result.copy()
            for i in np.flatnonzero(refine):
                point = {k: float(original[k].flat[i]) for k in GEOMETRY_FIELDS}
                with mp.workdps(110):
                    result.reshape(-1, 3)[i] = [
                        float(mp.log(x)) if x > 0 else -np.inf
                        for x in components_mp(point, self.model)
                    ]
        return np.where(valid[..., None], result, -np.inf)

    def logdensity(self, v):
        return logsumexp(np.log(self.mix) + self.component_logs(v), axis=-1)

    def variables(self, rng, n, component=None):
        if component is None:
            select = rng.choice(3, n, p=self.mix)
        else:
            assert component in [0, 1, 2]
            select = np.full(n, component)
        result = {k: np.empty(n) for k in [*GEOMETRY_FIELDS, "overall_phi"]}
        labels = np.empty(n, dtype="U40")
        for j in range(3):
            mask = select == j
            m = int(mask.sum())
            if not m:
                continue
            if j == 0:
                v = draw_legacy_full(rng, m)
                label = v["selected_proposal"]
            elif j == 1:
                inner = rng.choice(4, m, p=self.protection)
                v = {k: np.empty(m) for k in [*GEOMETRY_FIELDS, "overall_phi"]}
                label = np.empty(m, dtype="U40")
                for k in range(4):
                    use = inner == k
                    size = int(use.sum())
                    if not size:
                        continue
                    if k == 0:
                        u = np.column_stack(
                            [
                                _draw_grid(rng, size, self.pgrid),
                                _draw_grid(rng, size, self.ygrid),
                                geometry_open_unit(rng, size),
                            ]
                        )
                        part = from_unit(u, GEOMETRY_TAU * geometry_open_unit(rng, size))
                        part["delta_phi_qg"] = angle_draw(
                            rng, part["pT1"], part["pT2"], self._aw(u)
                        )
                        label[use] = "joint_adaptive"
                    else:
                        part = components_variables(rng, "ABC"[k - 1], size)
                        label[use] = "protect_" + "ABC"[k - 1]
                    for name in v:
                        v[name][use] = part[name]
            else:
                g = self.gap
                p = radial(rng, m, root_s(), True, g["p_median"], g["p_log_width"])
                q = radial(rng, m, root_s() - p, True, g["q_ratio"] * p, g["q_log_width"])
                dm = geometry_bounds(p, q)
                ch = rng.choice(3, m, p=g["d_weights"])
                d = np.empty(m)
                for k in range(3):
                    use = ch == k
                    size = int(use.sum())
                    d[use] = (
                        (2 * geometry_open_unit(rng, size) - 1) * dm[use]
                        if k == 0
                        else normdraw(
                            rng,
                            size,
                            -dm[use],
                            dm[use],
                            g["d_mean"] if k == 1 else -g["d_mean"],
                            g["d_width"],
                        )
                    )
                _, yl, span = geometry_bounds(p, q, d)
                Y = normdraw(rng, m, yl, yl + span, g["Y_mean"], g["Y_width"])
                v = dict(
                    pT1=p,
                    pT2=q,
                    y1=Y + d / 2,
                    y2=Y - d / 2,
                    delta_phi_qg=angle_draw(rng, p, q, PRIOR),
                    overall_phi=GEOMETRY_TAU * geometry_open_unit(rng, m),
                )
                label = "large_gap"
            for k in result:
                result[k][mask] = v[k]
            labels[mask] = label
        result["selected_proposal"] = labels
        if not np.all(geometry_support(result)):
            bad = np.flatnonzero(~geometry_support(result))
            raise ArithmeticError("Generated support refusal, no redraw: " + str(bad[:10].tolist()))
        return result


def uniform(rng, size, low, high):
    return low + (high - low) * geometry_open_unit(rng, size)


def normal_mixture(rng, size, low, high, mean, width, broad_fraction):
    broad = geometry_open_unit(rng, size) < broad_fraction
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


def sample_born_window(rng, size):
    low, high = settings()["sampling"]["hard_pt_GeV"]
    p = np.exp(uniform(rng, size, math.log(low), math.log(min(high, maximum()))))
    shape = born_shape()
    y, broad = normal_mixture(rng, size, *limits(p), shape["rapidity_mean"],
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
    shape = born_shape()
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
    p, q, y1, y2, phi = (mp.mpf(float(variables[key])) for key in GEOMETRY_FIELDS)
    if windows is None:
        windows = (settings()["sampling"]["hard_pt_GeV"],) * 2
    (p_low, p_high), (q_low, q_high) = [tuple(map(mp.mpf, axis)) for axis in windows]
    energy, x0 = mp.mpf(root_s()), mp.mpf(str(settings()["target"]["gbw"]["x_start"]))
    maximum_sum = energy * mp.sqrt(x0)
    p_max, q_max = min(p_high, maximum_sum - q_low), min(q_high, maximum_sum - p)
    if not (p_low < p < p_max and q_low < q < q_max and GEOMETRY_LO <= phi < GEOMETRY_LO + GEOMETRY_TAU):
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
