"""Exact longitudinal-support map and density in dyq d2pq dyg d2pg.

The base cube uses two softened-power-law radial CDFs, followed by a
conditional rapidity gap, average rapidity and relative azimuth. There are
no measurement cuts. Numerical refusals are explicit, never redrawn.
"""

from ..runtime import root_s, settings
import math
import numpy as np
import mpmath as mp

TAU = 2 * math.pi
LO = -math.pi / 2
SCALE = 2.0
FIELDS = ("pT1", "pT2", "y1", "y2", "delta_phi_qg")


def arrays(v):
    return np.broadcast_arrays(*[np.asarray(v[k], dtype=float) for k in FIELDS])


def radial_cdf(p, maximum):
    # Dividing a tiny p by a large maximum first loses positive subnormal
    # values. This equivalent ordering retains them without a lower pT cut.
    return (p / (p + SCALE)) * (1 + SCALE / maximum)


def radial_inverse(u, maximum):
    return SCALE * maximum * u / (SCALE + maximum * (1 - u))


def radial_logpdf(p, maximum):
    return math.log(SCALE) + np.log(maximum + SCALE) - np.log(maximum) - 2 * np.log(p + SCALE)


def remaining(p, q):
    # E-max is exact by Sterbenz near the limiting p+q=E boundary.
    return (root_s() - np.maximum(p, q)) - np.minimum(p, q)


def bounds(p, q, d=None):
    p, q = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(q, dtype=float))
    gap = remaining(p, q)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        lr = np.log(gap) + np.log(root_s() + p + q) - math.log(2) - np.log(p) - np.log(q)
        logx = np.logaddexp(0, lr)
        dmax = logx + np.log1p(np.sqrt(-np.expm1(-2 * logx)))
    if d is None:
        return dmax
    d = np.broadcast_to(np.asarray(d, dtype=float), p.shape)
    la = np.logaddexp(np.log(p) + d / 2, np.log(q) - d / 2)
    lb = np.logaddexp(np.log(p) - d / 2, np.log(q) + d / 2)
    low = lb - math.log(root_s())
    high = math.log(root_s()) - la
    span = high - low
    refine = (gap > 0) & (p > 0) & (q > 0) & (np.abs(d) < dmax) & (span < 1e-6)
    if np.any(refine):
        low = low.copy()
        span = span.copy()
        for index in zip(*np.where(np.atleast_1d(refine))):
            flat = np.ravel_multi_index(index, np.atleast_1d(refine).shape)
            with mp.workdps(90):
                pp, qq, dd = map(mp.mpf, (p.flat[flat], q.flat[flat], d.flat[flat]))
                E = mp.mpf(root_s())
                aa = pp * mp.exp(dd / 2) + qq * mp.exp(-dd / 2)
                bb = pp * mp.exp(-dd / 2) + qq * mp.exp(dd / 2)
                low.flat[flat] = float(mp.log(bb / E))
                span.flat[flat] = float(mp.log(E * E / (aa * bb)))
    return dmax, low, span


def from_unit(u, overall_phi=None):
    u = np.asarray(u, dtype=float)
    if u.ndim != 2 or u.shape[1] != 5 or not np.all(np.isfinite(u) & (u > 0) & (u < 1)):
        raise ValueError("Cube coordinates must be strictly inside (0,1)^5")
    p = radial_inverse(u[:, 0], root_s())
    q = radial_inverse(u[:, 1], root_s() - p)
    dmax = bounds(p, q)
    d = (2 * u[:, 2] - 1) * dmax
    _, low, span = bounds(p, q, d)
    Y = low + u[:, 3] * span
    v = dict(pT1=p, pT2=q, y1=Y + d / 2, y2=Y - d / 2, delta_phi_qg=LO + TAU * u[:, 4])
    if overall_phi is not None:
        v["overall_phi"] = np.broadcast_to(np.asarray(overall_phi), p.shape).copy()
    return v


def _refine_point(p, q, y1, y2):
    """Classify the specified float point, without moving its coordinates."""
    with mp.workdps(90):
        p, q, y1, y2 = map(mp.mpf, (float(p), float(q), float(y1), float(y2)))
        E = mp.mpf(root_s())
        s = mp.mpf(2)
        plus = (p * mp.exp(y1) + q * mp.exp(y2)) / E
        minus = (p * mp.exp(-y1) + q * mp.exp(-y2)) / E
        if not (p > 0 and q > 0 and plus < 1 and minus < 1):
            return None
        d = y1 - y2
        Y = (y1 + y2) / 2
        dm = mp.acosh((E * E - p * p - q * q) / (2 * p * q))
        a = p * mp.exp(d / 2) + q * mp.exp(-d / 2)
        b = p * mp.exp(-d / 2) + q * mp.exp(d / 2)
        yl = mp.log(b / E)
        span = mp.log(E * E / (a * b))
        units = [
            p / E * (E + s) / (p + s),
            q / (E - p) * (E - p + s) / (q + s),
            (d + dm) / (2 * dm),
            (Y - yl) / span,
        ]
        lp = lambda x, M: mp.log(s) + mp.log(M + s) - mp.log(M) - 2 * mp.log(x + s)
        logq0 = (
            lp(p, E)
            + lp(q, E - p)
            - mp.log(2 * dm)
            - mp.log(span)
            - 2 * mp.log(2 * mp.pi)
            - mp.log(p * q)
        )
        return list(map(float, units)), float(logq0)


def to_unit(v):
    p, q, y1, y2, phi = arrays(v)
    shape = p.shape
    basic = (
        np.isfinite(p + q + y1 + y2 + phi)
        & (p > 0)
        & (q > 0)
        & (remaining(p, q) > 0)
        & (phi >= LO)
        & (phi < LO + TAU)
    )
    pp = np.where(basic, p, 1.0)
    qq = np.where(basic, q, 1.0)
    dd = np.where(basic, y1 - y2, 0.0)
    dmax, low, span = bounds(pp, qq, dd)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        u = np.stack(
            [
                radial_cdf(pp, root_s()),
                radial_cdf(qq, root_s() - pp),
                (dd + dmax) / (2 * dmax),
                ((y1 + y2) / 2 - low) / span,
                (phi - LO) / TAU,
            ],
            axis=-1,
        )
        logq0 = (
            radial_logpdf(pp, root_s())
            + radial_logpdf(qq, root_s() - pp)
            - np.log(2 * dmax)
            - np.log(span)
            - 2 * math.log(TAU)
            - np.log(pp)
            - np.log(qq)
        )
    refine = basic & (
        (span < 1e-6)
        | np.any((u[..., :2] <= 0) | (u[..., :2] >= 1), axis=-1)
        | (u[..., 2] < 1e-9)
        | (u[..., 2] > 1 - 1e-9)
        | (u[..., 3] < 1e-9)
        | (u[..., 3] > 1 - 1e-9)
    )
    if np.any(refine):
        u = u.copy()
        logq0 = logq0.copy()
        for i in np.flatnonzero(refine):
            result = _refine_point(p.flat[i], q.flat[i], y1.flat[i], y2.flat[i])
            if result is None:
                basic.flat[i] = False
            else:
                u.reshape(-1, 5)[i, :4] = result[0]
                logq0.flat[i] = result[1]
    # A strictly physical point may have a CDF rounded to 0/1. Such radial
    # and rapidity cases were classified with strict x support in the scalar
    # refinement above; use the corresponding edge-cell limit for the PDF.
    # This does not admit physical endpoints or change the sampling domain.
    valid = basic & np.all(np.isfinite(u) & (u >= 0) & (u <= 1), axis=-1) & np.isfinite(logq0)
    return u, np.where(valid, logq0, -np.inf), valid


def support(v):
    return to_unit(v)[2]


def log_abs_jacobian(u):
    """Six-dimensional measure: also includes the uniform overall angle."""
    v = from_unit(u)
    p, q = v["pT1"], v["pT2"]
    d = v["y1"] - v["y2"]
    dm, _, span = bounds(p, q, d)
    return (
        np.log(p)
        + np.log(q)
        - radial_logpdf(p, root_s())
        - radial_logpdf(q, root_s() - p)
        + np.log(2 * dm)
        + np.log(span)
        + 2 * math.log(TAU)
    )


def open_unit(rng, shape):
    u = rng.random(shape)
    if not np.all((u > 0) & (u < 1)):
        raise ArithmeticError("Measure-zero RNG endpoint: explicit numerical refusal, no redraw")
    return u
