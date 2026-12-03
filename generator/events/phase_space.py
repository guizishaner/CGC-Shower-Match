"""Kinematics, support and transformations of sampled variables."""

import math
import mpmath as mp
import numpy as np
from dataclasses import dataclass

from generator.config import root_s, settings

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


LD = np.longdouble


@dataclass(frozen=True)
class History:
    born: np.ndarray
    t: float
    z: float
    jacobian: float
    mass2: float
    dipole2: float = 0.0
    beta: float = 0.0
    phi: float = 0.0


def norm(p):
    return np.sqrt(np.dot(p, p))


def vector(row):
    return np.array([row[k] for k in ("E", "px", "py", "pz")], dtype=LD)


def massless(spatial):
    return np.r_[norm(spatial), spatial]


def on_shell(v):
    return massless(np.asarray(v, dtype=LD)[1:])


def lightfront(p):
    large = p[0] + abs(p[3])
    small = np.dot(p[1:3], p[1:3]) / large
    return (large, small) if p[3] >= 0 else (small, large)


def pair_mass2(q, g):
    qplus, qminus = lightfront(q)
    gplus, gminus = lightfront(g)
    ptq, ptg = norm(q[1:3]), norm(g[1:3])
    rapidity_gap = np.log(qplus / qminus / (gplus / gminus)) / 2
    angle = np.arctan2(g[2], g[1]) - np.arctan2(q[2], q[1])
    return 4 * ptq * ptg * (np.sinh(rapidity_gap / 2) ** 2 + np.sin(angle / 2) ** 2)


def inverse_i(q, g):
    """Massless hard-only recoil, dPhi_H=J dPhi_B dt dz dphi."""
    k = q + g
    kt2 = np.dot(k[1:3], k[1:3])
    if kt2 <= 0:
        return None
    w = pair_mass2(q, g)
    z = kt2 / (kt2 + w)
    if not 0 < z < 1:
        return None
    kp, km = np.array(lightfront(q)) + np.array(lightfront(g))
    u = lightfront(g)[1] / km
    pplus = z * kp
    born = np.array([(pplus + km) / 2, *k[1:3], (pplus - km) / 2], dtype=LD)
    transverse = g[1:3] - u * k[1:3]
    phi = float(np.arctan2(transverse[1], transverse[0]))
    return History(born, float(u * w), float(z), float(1 / (2 * z * (1 - z))), float(w), phi=phi)


def fsr_parent(q, g):
    """Project a real pair to an on-shell Born point at fixed P+ and P_T."""
    plus = lightfront(q)[0] + lightfront(g)[0]
    transverse = q[1:3] + g[1:3]
    minus = np.dot(transverse, transverse) / plus
    return np.array([(plus + minus) / 2, *transverse, (plus - minus) / 2], dtype=LD)


def inverse_f(q, g, born, recoiler):
    """Invert the native q + lightlike target dipole in the dy d2p measure."""
    qp, gp = lightfront(q)[0], lightfront(g)[0]
    s = (qp + gp) * (LD(recoiler["E"]) - LD(recoiler["pz"]))
    w = pair_mass2(q, g)
    if not 0 < w < s:
        return None
    zl = qp / (qp + gp)
    beta = (s - w) / (s + w)
    z = (w + (s - w) * zl) / (s + w)
    t = w * z * (1 - z)
    # dPhi_H/dPhi_B = dw dz_lc dphi/2, with dz_native = beta dz_lc at fixed w.
    jacobian = 1 / (2 * beta * z * (1 - z))
    ell = q[1:3] - zl * (q[1:3] + g[1:3])
    phi = np.arctan2(ell[1], ell[0])
    return History(born, float(t), float(z), float(jacobian), float(w), float(s), float(beta), float(phi))


def projected_pair(q, g, sqrt_s):
    return {"x1": str(lightfront(q)[0] / sqrt_s), "x2": str(lightfront(g)[0] / sqrt_s),
            "p1": [str(v) for v in q[1:3]], "p2": [str(v) for v in g[1:3]]}


def local_region(point, *, limits=None):
    """Use the same real-phase-space region for inverse and forward subtraction."""
    cfg = settings()
    with mp.workdps(60):
        x1, x2 = mp.mpf(point.x1), mp.mpf(point.x2)
        xp = x1 + x2
        if not (x1 > 0 and x2 > 0 and xp < 1):
            return False
        p2 = mp.fsum(mp.mpf(v)**2 for v in point.p1)
        q2 = mp.fsum(mp.mpf(v)**2 for v in point.p2)
        if limits is None:
            limits = cfg["sampling"].get("h_pt_GeV", cfg["sampling"].get("hard_pt_GeV", (0., math.inf)))
        lo, hi = map(mp.mpf, limits)
        xh = (p2 / x1 + q2 / x2) / root_s()**2
        return (lo**2 < p2 < hi**2 and lo**2 < q2 < hi**2
                and 0 < xh < mp.mpf(str(cfg["target"]["gbw"]["x_start"])))


def transverse_pair(p1T, p2T, delta_phi):
    if not all(math.isfinite(p) and p > 0 for p in (p1T, p2T)) or not math.isfinite(delta_phi):
        raise ValueError("The pair requires positive finite pT and a finite azimuthal angle")
    phi = abs(math.remainder(delta_phi, math.tau))
    # Keep K_T exactly zero for equal transverse momenta at the back-to-back endpoint.
    py = 0.0 if phi == math.pi else p2T * math.sin(phi)
    return phi, (p1T, 0), (p2T * math.cos(phi), py)
