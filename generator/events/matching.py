"""Evaluate native first-emission rates and inverse counters."""

import ctypes
import functools
import math
import mpmath as mp
import numpy as np
import os

from generator.config import root_s, settings
from generator.events.partons import (
    FixedFakeBudgetError,
    begin,
    born_from_state,
    close_beam,
    empty_beam_support,
    h_classes,
    lightcone,
    quark_input,
    term,
    total as physical_total,
)
from generator.events.phase_space import fsr_parent, inverse_f, inverse_i, lightfront, norm
from generator.events.programs import evolve, shower_inputs
from generator.hard.coefficients import local_counter
from generator.hard.common_fraction import Estimate
from generator.hard.physical_fraction import BornPoint
from generator.tables.read import TableCoverageError, TablePrecisionError

PI = math.pi


CF = 4 / 3


TINY = 0.25e-6


def floor_F():
    return settings()["scales"]["Q_stop_F_GeV"] ** 2


def floor_I():
    return settings()["scales"]["Q_stop_I_GeV"] ** 2


def charm_mass():
    return settings()["native"]["shower_charm_mass_GeV"]


def bottom_mass():
    return settings()["native"]["shower_bottom_mass_GeV"]


class Native:
    def __init__(self, path, pdf_path):
        self.lib = ctypes.CDLL(str(path))
        self.lib.first_configure.argtypes = [ctypes.c_char_p]
        self.lib.first_configure.restype = ctypes.c_int
        if self.lib.first_configure(os.environ["GBW_NATIVE_PARAMETERS"].encode()):
            raise RuntimeError("First-rate native configuration refused")
        p = ctypes.POINTER(ctypes.c_double)
        d = ctypes.c_double
        i = ctypes.c_int
        for name, args, ret in [
            ("first_alpha", [d], d),
            ("first_lambda3", [], d),
            ("first_freeze_scale2", [], d),
            ("first_threshold", [i], d),
            ("first_xf", [i, d, d], d),
            ("first_pdf_init", [ctypes.c_char_p], None),
            ("first_alpha_array", [i, p, p], None),
            ("first_xf_array", [i, i, p, d, p], None),
        ]:
            f = getattr(self.lib, name)
            f.argtypes = args
            f.restype = ret
        self.ptr = p
        self.lib.first_pdf_init(str(pdf_path).encode())
        self.lambda3 = self.lib.first_lambda3()
        self.freeze2 = self.lib.first_freeze_scale2()

    def alpha(self, t, ff=False):
        t = np.atleast_1d(t).astype("d")
        out = np.empty_like(t)
        self.lib.first_alpha_array(t.size, t.ctypes.data_as(self.ptr), out.ctypes.data_as(self.ptr))
        if ff:
            mask = t < 2.25
            out[mask] = np.minimum(out[mask], 2 * PI / (4.5 * np.log(t[mask] / self.lambda3**2)))
        return out

    def xf(self, id, x, t):
        x = np.atleast_1d(x).astype("d")
        out = np.empty_like(x)
        self.lib.first_xf_array(
            x.size, id, x.ctypes.data_as(self.ptr), float(t), out.ctypes.data_as(self.ptr)
        )
        return out

    def component(self, id, x, t, state):
        q = self.xf(id, x, t)
        if state == "valence":
            return np.maximum(0, q - self.xf(-id, x, t)) if id in [1, 2] else np.zeros_like(q)
        assert state == "sea"
        return np.maximum(0, self.xf(-id, x, t) if id in [1, 2] else q)


@functools.lru_cache(None)
def nodes(n):
    return np.polynomial.legendre.leggauss(n)


def sinmap(a, b, n):
    x, w = nodes(n)
    theta = PI * (1 + x) / 4
    return a + (b - a) * np.sin(theta) ** 2, w * (b - a) * np.sin(2 * theta) * PI / 4


def guard(native, pdg, x, T, state, xmax):
    entry = T
    cut = floor_I()
    records = []
    z0 = x / xmax
    while entry > floor_I():
        lower = max(
            floor_I(),
            (
                bottom_mass() ** 2
                if entry > bottom_mass() ** 2
                else charm_mass() ** 2 if entry > charm_mass() ** 2 else floor_I()
            ),
        )
        zm = T / (T + lower)
        kernel = None
        if z0 < zm:
            if state == "valence":
                root = lambda z: (1 + math.sqrt(z)) / (1 - math.sqrt(z))
                kernel = 2 * CF * math.log(root(zm) / root(z0))
            else:
                den = max(1e-10, float(native.component(pdg, x, entry, state)[0]))
                g = max(0, float(native.xf(21, x, entry)[0]))
                kernel = (
                    2 * CF * 1.15 * math.log((1 - z0) / (1 - zm)) + 0.5 * 1.35 * (zm - z0) * g / den
                )
        records.append(dict(entry=entry, lower=lower, zmax=zm, kernel=kernel))
        if kernel is not None and kernel < 1e-6:
            cut = entry
            break
        if lower == floor_I():
            break
        entry = lower
    return dict(cutoff=cut, records=records)


def qT_fraction(t, z, T):
    u = z * t / ((1 - z) * T)
    ell = np.sqrt(np.maximum(0, t * (1 - u)))
    a = u * u * T + ell * ell
    b = 2 * u * math.sqrt(T) * ell
    lo = np.divide(floor_I() - a, b, out=np.full_like(b, -np.inf), where=b > 0)
    hi = np.divide(T - a, b, out=np.full_like(b, np.inf), where=b > 0)
    out = (np.arccos(np.clip(lo, -1, 1)) - np.arccos(np.clip(hi, -1, 1))) / PI
    out = np.where(b == 0, ((a >= floor_I()) & (a <= T)).astype(float), out)
    return np.maximum(0, out)


def native_angular_knots(t, T, zmin, zmax):
    K = math.sqrt(T)
    rt = math.sqrt(t)
    cuts = [zmin, zmax]
    for d in [-math.sqrt(floor_I()), math.sqrt(floor_I()), -K, K]:
        disc = t - 4 * K * (d - K)
        if disc < 0:
            continue
        for s in [-1, 1]:
            for sign in [-1, 1]:
                v = (s * rt + sign * math.sqrt(disc)) / (2 * K)
                if 0 < v < 1:
                    u = 1 - v * v
                    z = u * T / (t + u * T)
                    if zmin < z < zmax:
                        cuts.append(z)
    return sorted(set(cuts))


def native_integrate_I(
    native, born, meta, threshold, summary, lower=0, orders=(16, 32, 64, 128, 256, 512)
):
    T = born["cap"] ** 2
    x = born["xp"]
    pdg = born["pdg"]
    xmax = float(summary["native_xMax"])
    state = "valence" if int(meta["companion"]) == -3 else "sea"
    technical = guard(native, pdg, x, T, state, xmax)
    lo = max(floor_I(), lower, technical["cutoff"])
    remaining = root_s() - float(born["xA"]) * root_s()
    den = 1 - threshold / (root_s() * remaining)
    zmin = max(x / xmax, x / den) if den > 0 and remaining > 0 else 1.0
    if lo >= T or zmin >= 1:
        return dict(status="PASS_EMPTY_NATIVE_I", A=0.0, error=0.0, values=[], guard=technical)
    # zmax(t) > zmin is a quadratic support condition. Resolve its upper
    # endpoint before quadrature so a narrow lens is not hidden in zeros.
    limit = T * (1 - zmin) / zmin
    discriminant = limit * (limit - 4 * TINY)
    if discriminant <= 0:
        return dict(status="PASS_EMPTY_NATIVE_I", A=0.0, error=0.0, values=[], guard=technical)
    upper = min(T, math.nextafter((limit + math.sqrt(discriminant)) / 2, math.inf))
    if lo >= upper:
        return dict(status="PASS_EMPTY_NATIVE_I", A=0.0, error=0.0, values=[], guard=technical)
    if len(orders) < 2:
        raise ValueError("ISR rate integration needs at least two quadrature orders")
    p0 = float(summary["native_pT0Ref"])
    root = float(summary["native_rootS"])
    ref = float(summary["native_ecmRef"])
    power = float(summary["native_ecmPow"])
    p0 = (
        p0 * (root / ref) ** power
        if int(summary["native_pT0parametrization"]) == 0
        else p0 + power * math.log(root / ref)
    )
    knots = sorted(
        set(
            [lo, upper]
            + [
                v
                for v in [charm_mass() ** 2, bottom_mass() ** 2, 2.25 - p0 * p0, 23.04 - p0 * p0]
                if lo < v < upper
            ]
        )
    )
    values = []
    for n in orders:
        A = 0.0
        for left, right in zip(knots, knots[1:]):
            logt, wt = sinmap(math.log(left), math.log(right), n)
            tt = np.exp(logt)
            alpha = native.alpha(tt + p0 * p0)
            for t, w, al in zip(tt, wt, alpha):
                zmax = T * (t - TINY) / (t * t + T * (t - TINY))
                if zmax <= zmin:
                    continue
                denominator = max(1e-10, float(native.component(pdg, x, t, state)[0]))
                inner = 0.0
                cuts = native_angular_knots(t, T, zmin, zmax)
                for a, b in zip(cuts, cuts[1:]):
                    y, wy = sinmap(math.log(a / (1 - a)), math.log(b / (1 - b)), n)
                    z = 1 / (1 + np.exp(-y))
                    W = native.component(pdg, x / z, t, state) / denominator
                    raw = 0.5 * (1 + z * z) * W * (np.sqrt(z) if state == "valence" else 1 / 1.15)
                    proposal = (
                        2 / ((1 - z) * np.sqrt(z)) if state == "valence" else 2 * 1.15 / (1 - z)
                    )
                    inner += float(
                        np.dot(
                            wy, proposal * np.minimum(1, raw) * qT_fraction(t, z, T) * z * (1 - z)
                        )
                    )
                A += w * al / (2 * PI) * CF * t / (t + p0 * p0) * inner
        values.append(dict(order=n, A=float(A)))
        if len(values) > 1:
            err = abs(A - values[-2]["A"]) + abs(A) * 1e-10
            if err <= settings()["numerics"]["event_relative"] * abs(A):
                return dict(
                    status="PASS_NATIVE_I_RATE",
                    A=float(A),
                    error=float(err),
                    values=values,
                    guard=technical,
                    zmin=zmin,
                    pT0=p0,
                )
    return dict(
        status="REFUSED_NATIVE_I_CONVERGENCE",
        A=float(A),
        error=float(err),
        values=values,
        guard=technical,
        zmin=zmin,
        pT0=p0,
    )


def dipole(parent, recoiler):
    # Use longdouble for the boosted invariant and light-front basis.
    v = lambda r: np.array([r[k] for k in ["E", "px", "py", "pz"]], dtype=np.longdouble)
    p, r = v(parent), v(recoiler)
    if recoiler["origin"] == "target_fsr":
        # r has only a minus component. The dipole z and light-front z share
        # an axis, with z_native - 1/2 = beta * (z_lc - 1/2).
        s = float((p[0] + p[3]) * (r[0] - r[3]))
        return dict(s=s, mr=0., root=math.sqrt(s), gamma=1., corrected=s, Qd2=s)
    Q = p + r
    s = Q[0] ** 2 - np.dot(Q[1:], Q[1:])
    mr = np.longdouble(recoiler["m"])
    root = np.sqrt(s)
    E = (s - mr * mr) / (2 * root)
    u = Q / root
    n = (p - E * u) / E
    gamma = (n[0] + n[3]) / (u[0] + u[3])
    assert s > mr * mr and abs(gamma) < 1
    return dict(
        s=float(s),
        mr=float(mr),
        root=float(root),
        gamma=float(gamma),
        corrected=float((root - mr) ** 2),
        Qd2=float((s - mr * mr) ** 2 / s),
    )


def ff_bulk(native, d, C, lo, n):
    T = min(C, d["corrected"] / 4)
    knots = sorted(
        set([lo, T] + [v for v in [native.freeze2, math.e * native.lambda3**2, 2.25, 23.04] if lo < v < T])
    )
    A = 0.0
    for left, right in zip(knots, knots[1:]):
        logt, w = sinmap(math.log(left), math.log(right), n)
        t = np.exp(logt)
        c = (np.sqrt(t * d["s"]) - t) / (d["s"] - d["mr"] ** 2)
        assert np.all((c > 0) & (c <= 0.25 + 1e-12))
        eta = 2 * c / (1 + np.sqrt(np.maximum(0, 1 - 4 * c)))
        integral = 2 * np.log((1 - eta) / eta) - 1.5 + 3 * eta
        A += np.dot(w, native.alpha(t, True) * CF / (2 * PI) * integral)
    return float(A)


def ff_lens(native, d, C, lo, n):
    s = d["s"]
    m2 = d["mr"] ** 2
    gamma = d["gamma"]
    if m2 == 0 and gamma == 1:
        # w*z_lc*(1-z_lc) <= w*z_native*(1-z_native) throughout this dipole.
        return 0.0
    wmin = 4 * C
    wnative = math.sqrt(C) * (s - m2) / (math.sqrt(s) - math.sqrt(C)) if s > C else d["corrected"]
    wmax = min(wnative, d["corrected"])
    if wmax <= wmin or lo >= C:
        return 0.0
    if gamma >= 0:
        # End the quadrature at the actual LC-veto support. Integrating the
        # long zero interval can make two low orders miss the whole lens.
        g2 = gamma * gamma
        D = s - m2
        a = s - C * (1 - g2)
        b = 2 * C * (1 - g2) * D + 4 * C * g2 * s
        c = C * (1 - g2) * D * D
        support = (b + math.sqrt(b * b + 4 * a * c)) / (2 * a)
        wmax = min(wmax, support)
        if wmax <= wmin:
            return 0.0
    logw, ww = sinmap(math.log(wmin), math.log(wmax), n)
    total = 0.0
    for w, wx in zip(np.exp(logw), ww):
        beta2 = 1 - 4 * w * s / (s + w - m2) ** 2
        if beta2 <= 0:
            continue
        beta = math.sqrt(beta2)
        edge = math.sqrt(max(0, 1 - 4 * C / w))
        A = (beta + gamma) / (1 + beta * gamma)
        B = math.sqrt(max(0, (1 - beta2) * (1 - gamma * gamma))) / (1 + beta * gamma)
        left = edge / beta
        right = 1.0 if abs(A) <= edge else abs(A) * edge + B * math.sqrt(1 - edge * edge)
        right = min(right, math.sqrt(max(0, 1 - 4 * lo / w)) / beta)
        if right <= left:
            continue
        cuts = sorted(
            set(
                [left, right]
                + [
                    v
                    for v in [
                        a * A * edge + b * B * math.sqrt(1 - edge * edge)
                        for a in [-1, 1]
                        for b in [-1, 1]
                    ]
                    if left < v < right
                ]
            )
        )
        inner = 0.0
        for a, b in zip(cuts, cuts[1:]):
            c, wc = sinmap(a, b, n)
            z = (1 + beta * c) / 2
            t = w * z * (1 - z)
            mean = A * c
            amp = B * np.sqrt(np.maximum(0, 1 - c * c))

            def cdf(e):
                q = np.divide(e - mean, amp, out=np.zeros_like(amp), where=amp > 0)
                return np.where(
                    amp > 0, 1 - np.arccos(np.clip(q, -1, 1)) / PI, (mean <= e).astype(float)
                )

            fraction = cdf(edge) - cdf(-edge)
            weight = beta / 2 * (8 / (1 - beta * beta * c * c) - 3)
            inner += np.dot(wc, weight * fraction * native.alpha(t, True))
        total += wx * inner * CF / (2 * PI)
    return float(total)


def integrate_F(native, parent, recoiler, cap, lower=0, orders=(16, 32, 64, 128, 256, 512)):
    d = dipole(parent, recoiler)
    C = cap * cap
    lo = max(floor_F(), lower)
    T = min(C, d["corrected"] / 4)
    if lo >= T:
        return dict(status="PASS_EMPTY_NATIVE_F", A=0.0, error=0.0, values=[], domain=d)
    if len(orders) < 3:
        raise ValueError("FSR rate integration needs at least three quadrature orders")
    values = []
    err = float("inf")
    for n in orders:
        bulk = ff_bulk(native, d, C, lo, n)
        lens = ff_lens(native, d, C, lo, n)
        A = bulk - lens
        assert A >= 0 and lens >= 0
        values.append(dict(order=n, A=A, bulk=bulk, lens=lens))
        if len(values) > 2:
            prev = values[-2]
            older = values[-3]
            recent = abs(bulk - prev["bulk"]) + abs(lens - prev["lens"])
            previous = abs(prev["bulk"] - older["bulk"]) + abs(prev["lens"] - older["lens"])
            err = 4 * max(recent, previous) + abs(A) * 1e-10
            if err <= settings()["numerics"]["event_relative"] * abs(A):
                return dict(status="PASS_NATIVE_F_RATE", A=A, error=err, values=values, domain=d)
    return dict(status="REFUSED_NATIVE_F_CONVERGENCE", A=A, error=err, values=values, domain=d)


def roots(a, b, c):
    delta = b*b - 4*a*c
    if delta < 0:
        return ()
    q = -.5 * (b + math.copysign(math.sqrt(delta), b))
    return (q/a, c/q) if q else (-b/(2*a),)


def azimuth_below(limit, center, radius):
    """Azimuthal fraction where |center+radius*unit(phi)| <= limit."""
    c = (limit*limit - center*center - radius*radius) / (2*center*radius)
    return np.arccos(-np.clip(c, -1., 1.)) / math.pi


def recoil_angular_knots(t, p, lo, hi, cuts):
    points = [lo, hi]
    for k in cuts:
        for sign in (-1, 1):
            points.extend(u for u in roots(p*p, t + sign*2*k*p, k*k - t) if lo < u < hi)
    return sorted(set(points))


def scale_knots(lo, hi, p, c, cuts, native):
    points = [charm_mass()**2, bottom_mass()**2, 2.25, 23.04, native.freeze2]
    for k in cuts:
        points.append(4*p*(k-p))
        for sign in (-1, 1):
            points.extend(roots(p*p*c*c + c, sign*2*k*p*c - 1, k*k))
            den = p - k + sign*math.sqrt(TINY)
            if den:
                points.append(p*TINY/den)
    return sorted({lo, hi, *(t for t in points if lo < t < hi)})


def recoil_integrate_I(native, born, active, summary, meta, lower):
    """Retain the actual light-quark ISR kernel and integrate the new azimuth gate."""
    hard, = [r for r in active if r["origin"] == "hard"]
    p = math.hypot(float(hard["px"]), float(hard["py"]))
    xp, pdg, cap = (born[k] for k in ("xp", "pdg", "cap"))
    plus = xp * root_s()
    hard_plus = float(hard["E"]) + float(hard["pz"])
    m2_reduced = plus * (p*p/hard_plus)
    ap, am, tx, ty = map(float, lightcone(*physical_total(active)))
    end, = close_beam(active, meta)
    end_e, end_z = float(end["E"]), float(end["pz"])
    rem_minus = root_s() - am - (end_e-end_z)
    max_plus = root_s() - (ap-plus) - (end_e+end_z) - (tx*tx + ty*ty)/rem_minus
    xmax = float(summary["native_xMax"])
    zmin = max(xp/xmax, plus/max_plus)
    state = "valence" if int(summary["initial_active_companion"]) == -3 else "sea"
    domain = dict(x_state=state, reduced_GeV2=m2_reduced, zmin=zmin)
    if float(summary["native_pT0Ref"]) != 0 or summary["hard_only_ISR"] != "1":
        raise ArithmeticError("The first rate must use the new zero-screening native clock")
    cut = floor_I()
    lo = max(cut, lower)
    empty = dict(A=0., error=0., order=0, **domain)
    if lo >= cap*cap or zmin >= 1:
        return empty
    # A tiny native trial overestimate terminates before any branching.
    a = cap*cap
    while a > lo:
        b = max(lo, bottom_mass()**2 if a > bottom_mass()**2 else
                charm_mass()**2 if a > charm_mass()**2 else lo)
        zm, z0 = m2_reduced/(m2_reduced+b), xp/xmax
        if z0 < zm:
            if state == "valence":
                f = lambda z: (1 + math.sqrt(z))/(1 - math.sqrt(z))
                overhead = 2*CF*math.log(f(zm)/f(z0))
            else:
                den = max(1e-10, float(native.component(pdg, xp, a, state)[0]))
                g = max(0., float(native.xf(21, xp, a)[0]))
                overhead = (2*CF*1.15*math.log((1-z0)/(1-zm))
                            + .5*1.35*(zm-z0)*g/den)
            if overhead < 1e-6:
                lo = max(lo, a)
                break
        a = b
    c = zmin / ((1-zmin)*m2_reduced)
    disc = 1 - 4*TINY*c
    if disc <= 0:
        return empty
    r = 1 + math.sqrt(disc)
    lo, hi = max(lo, 2*TINY/r), min(cap*cap, r/(2*c))
    if hi <= lo:
        return empty
    cuts = (math.sqrt(cut), cap)
    knots = scale_knots(lo, hi, p, c, cuts, native)
    history = []
    for n in (12, 24, 48, 96, 192, 384):
        integrated = 0.
        for left, right in zip(knots, knots[1:]):
            if right-left < 1e-13 * max(1., right):
                continue
            logt, wt = sinmap(math.log(left), math.log(right), n)
            ts = np.exp(logt)
            for t, w, alpha in zip(ts, wt, native.alpha(ts), strict=True):
                ulo, uhi = c*t, 1-TINY/t
                if ulo >= uhi:
                    continue
                bounds = recoil_angular_knots(t, p, ulo, uhi, cuts)
                grid, weights = [], []
                for u0, u1 in zip(bounds, bounds[1:]):
                    um = (u0+u1)/2
                    cm, rm = p*um, math.sqrt(t*(1-um))
                    if cm+rm <= cuts[0] or abs(cm-rm) >= cuts[1]:
                        continue
                    x, wx = sinmap(u0, u1, n)
                    grid.append(x)
                    weights.append(wx)
                if not grid:
                    continue
                u, wu = np.concatenate(grid), np.concatenate(weights)
                z = m2_reduced*u / (t + m2_reduced*u)
                center, radius = p*u, np.sqrt(t*(1-u))
                fraction = azimuth_below(cuts[1], center, radius) - azimuth_below(cuts[0], center, radius)
                den = max(1e-10, float(native.component(pdg, xp, t, state)[0]))
                pdf = native.component(pdg, xp/z, t, state)
                over = 1 / np.sqrt(z) if state == "valence" else 1.15
                clip = np.minimum(over, .5*(1+z*z)*pdf/den)
                integrated += w*alpha*CF/math.pi * np.dot(
                    wu, fraction*clip*m2_reduced/(t + m2_reduced*u))
        if history:
            error = abs(integrated-history[-1]) + abs(integrated)*1e-10
            if error <= 1e-12 + settings()["numerics"]["event_relative"]*abs(integrated):
                return dict(A=float(integrated), error=float(error), order=n, **domain)
        history.append(integrated)
    raise ArithmeticError(f"Hard recoil first ISR integral failed the convergence gate {history}")


def joint_rate(native, born, active, summary, meta, floor=0.):
    """Integrate the competitors on the same starting state used in native evolution."""
    radiator, = [r for r in active if r["origin"] == "hard"]
    partner = next((r for r in active if r["origin"] == "target_fsr"), None)
    i = recoil_integrate_I(native, born, active, summary, meta, lower=floor*floor)
    f = (integrate_F(native, radiator, partner, born["cap"], lower=floor*floor)
         if partner else dict(status="PASS_NO_TARGET_BUDGET", A=0., error=0., domain={}, values=[]))
    if not f["status"].startswith("PASS"):
        raise ArithmeticError(f"Native FSR first integral failed {f}")
    return dict(A=i["A"]+f["A"], error=i["error"]+f["error"], I=i["A"], F=f["A"],
                I_domain=i, F_domain=f["domain"], I_order=i["order"],
                F_order=f["values"][-1]["order"] if f["values"] else 0)


def matching_terms(native, draw, hard, born, active, summary, meta, first):
    """Supply the complete Born compensation from both accepted first-emission rates."""
    B, B_error = mp.mpf(hard["Born"]), mp.mpf(hard["Born_error"])
    den = draw["N"] * mp.mpf(draw["proposal_density"])
    full = joint_rate(native, born, active, summary, meta)
    A, error = mp.mpf(full["A"]), mp.mpf(full["error"])
    terms = [term("Born_times_actual_A", B * A / den,
                  (abs(B) * error + B_error * (abs(A) + error)) / den)]
    return terms, dict(full=full, first=first)


def born_rows(p, pdg):
    pt = norm(p[1:3])
    low, high = settings()["sampling"].get("hard_pt_GeV", (0., math.inf))
    plus, minus = lightfront(p)
    x, xb = plus / root_s(), minus / root_s()
    if not (low <= pt <= high and 0 < x < 1 and 0 < xb <= settings()["target"]["gbw"]["x_start"]):
        return None
    b = BornPoint(mp.mpf(str(x)), tuple(mp.mpf(str(v)) for v in p[1:3]))
    real = quark_input(b, pdg)["real"]
    if empty_beam_support(real) is not None:
        return None
    try:
        active, meta = begin(real, pdg)
    except FixedFakeBudgetError:
        return None
    return b, born_from_state(b, pdg), active, meta


def born_value(tables, history, pdg):
    plus, minus = lightfront(history.born)
    pt, x, xb = float(norm(history.born[1:3])), float(plus / root_s()), float(minus / root_s())
    coords = (pt, x, xb)
    try:
        values = tables.lookup("S", pdg, coords)
        return float(values["Born"]), float(values["Born_error"])
    except (TableCoverageError, TablePrecisionError):
        pass
    # Archived point repairs likewise replace B along with the N_i values.
    # The local D only needs that repair's analytic Born factor.
    if tables.s_xp_max is not None:
        x = min(x, tables.s_xp_max)
    evaluator = tables.coefficient_evaluator(pdg)
    provider = evaluator.provider
    b = BornPoint(mp.mpf(str(x)), (pt, 0))
    hard = provider.common(mp.mpf(str(xb)), provider.born_mu2(b))
    return float(hard.born(b.x, b.p)), 0.


def isr_rate(provider, born, t, z, component):
    x, pdg = born["xp"], born["pdg"]
    denominator = max(1e-10, float(provider.component(pdg, x, t, component)[0]))
    parent = float(provider.component(pdg, x / z, t, component)[0])
    ceiling = 1 / math.sqrt(z) if component == "valence" else 1.15
    accept = min(ceiling, .5 * (1 + z * z) * parent / denominator)
    return float(provider.alpha(t)[0]) * CF * accept / (2 * math.pi**2 * t * (1 - z))


def isr_accepted(provider, born, active, meta, summary, history, emitted):
    t, z = history.t, history.z
    pt = float(norm(emitted[1:3]))
    cap, xp, pdg = (born[k] for k in ("cap", "xp", "pdg"))
    low = floor_I()
    if not low <= t <= cap**2 or not math.sqrt(low) <= pt <= cap:
        return False
    p = born["K"]
    reduced = p[0]**2 + p[1]**2
    u = t*z / (reduced * (1-z))
    if not (0 < u < 1 and t*(1-u) >= TINY):
        return False
    ap, am, tx, ty = map(float, lightcone(*physical_total(active)))
    endpoint, = close_beam(active, meta)
    ee, pz = float(endpoint["E"]), float(endpoint["pz"])
    plus = xp * root_s()
    rem_minus = root_s() - am - (ee - pz)
    max_plus = root_s() - (ap - plus) - (ee + pz) - (tx*tx + ty*ty) / rem_minus
    xmax = float(summary["native_xMax"])
    if z < max(xp / xmax, plus / max_plus):
        return False
    # Match the native trial-envelope termination included in A_I.
    a = cap**2
    state = "valence" if int(summary["initial_active_companion"]) == -3 else "sea"
    while a > low:
        b = max(low, bottom_mass()**2 if a > bottom_mass()**2 else
                charm_mass()**2 if a > charm_mass()**2 else low)
        zm, z0 = reduced / (reduced + b), xp / xmax
        if z0 < zm:
            if state == "valence":
                f = lambda zz: (1 + math.sqrt(zz)) / (1 - math.sqrt(zz))
                overhead = 2 * CF * math.log(f(zm) / f(z0))
            else:
                den = max(1e-10, float(provider.component(pdg, xp, a, state)[0]))
                g = max(0., float(provider.xf(21, xp, a)[0]))
                overhead = (2 * CF * 1.15 * math.log((1-z0) / (1-zm))
                            + .5 * 1.35 * (zm-z0) * g / den)
            if overhead < 1e-6:
                return t >= a
        a = b
    return True


def fsr_rate(provider, t, z):
    return float(provider.alpha(t, ff=True)[0]) * CF * (1 + z*z) / (4 * math.pi**2 * t * (1-z))


def fsr_accepted(born, history):
    t, z, s = history.t, history.z, history.dipole2
    top = min(born["cap"]**2, s / 4)
    if not floor_F() <= t <= top:
        return False
    return z*(1-z) >= math.sqrt(t / s) - t / s


def counters(q, g, pdg, tables, pdf, provider, native, plan, folder, seed):
    """Sum every accepted Born ISR and FSR inverse in the certified archive window."""
    family_terms = {"I": Estimate(0), "F": Estimate(0)}
    fi = inverse_i(q, g)
    if fi is not None:
        data = born_rows(fi.born, pdg)
        if data is not None:
            _, born, active, meta = data
            if (floor_I() <= fi.t <= born["cap"]**2
                    and math.sqrt(floor_I()) <= norm(g[1:3]) <= born["cap"]):
                b, be = born_value(tables, fi, pdg)
                inputs = shower_inputs(folder / "isr-input", active, meta, [], born["cap"], 0)
                total_rate = 0.0
                for cls, probability in h_classes(pdf, pdg, born["xp"], born["cap"]):
                    if not probability:
                        continue
                    summary = evolve(native, inputs, folder / f"class-{cls}", plan, seed, "class_only", force=cls)
                    if int(summary["initial_active_companion"]) != cls:
                        raise AssertionError("Native class changed in the ISR inverse")
                    if isr_accepted(provider, born, active, meta, summary, fi, g):
                        flavour = "valence" if cls == -3 else "sea"
                        total_rate += float(probability) * isr_rate(provider, born, fi.t, fi.z, flavour)
                value = local_counter(b, Estimate(total_rate), fi.jacobian)
                family_terms["I"] = Estimate(value.value, be * total_rate / fi.jacobian)
    parent = fsr_parent(q, g)
    data = born_rows(parent, pdg)
    if data is not None:
        _, born, active, _ = data
        target = next((r for r in active if r["origin"] == "target_fsr"), None)
        ff = inverse_f(q, g, parent, target) if target else None
        if ff is not None and fsr_accepted(born, ff):
            b, be = born_value(tables, ff, pdg)
            rate = fsr_rate(provider, ff.t, ff.z)
            value = local_counter(b, Estimate(rate), ff.jacobian)
            family_terms["F"] = Estimate(value.value, be * rate / ff.jacobian)
    return family_terms
