"""Integrate and record the first-emission measure of the hard recoil clock."""

import math

import mpmath as mp
import numpy as np

from generator.io.fake_event import close_beam, lightcone
from generator.io.physical import total
from generator.matching import first_rates as rates
from generator.runtime import root_s, settings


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


def angular_knots(t, p, lo, hi, cuts):
    points = [lo, hi]
    for k in cuts:
        for sign in (-1, 1):
            points.extend(u for u in roots(p*p, t + sign*2*k*p, k*k - t) if lo < u < hi)
    return sorted(set(points))


def scale_knots(lo, hi, p, c, cuts, native):
    points = [rates.charm_mass()**2, rates.bottom_mass()**2, 2.25, 23.04, native.freeze2]
    for k in cuts:
        points.append(4*p*(k-p))
        for sign in (-1, 1):
            points.extend(roots(p*p*c*c + c, sign*2*k*p*c - 1, k*k))
            den = p - k + sign*math.sqrt(rates.TINY)
            if den:
                points.append(p*rates.TINY/den)
    return sorted({lo, hi, *(t for t in points if lo < t < hi)})


def integrate_I(native, born, active, summary, meta, lower):
    """Retain the actual light-quark ISR kernel and integrate the new azimuth gate."""
    hard, = [r for r in active if r["origin"] == "hard"]
    p = math.hypot(float(hard["px"]), float(hard["py"]))
    xp, pdg, cap = (born[k] for k in ("xp", "pdg", "cap"))
    plus = xp * root_s()
    hard_plus = float(hard["E"]) + float(hard["pz"])
    m2_reduced = plus * (p*p/hard_plus)
    ap, am, tx, ty = map(float, lightcone(*total(active)))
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
    cut = rates.floor_I()
    lo = max(cut, lower)
    empty = dict(A=0., error=0., order=0, **domain)
    if lo >= cap*cap or zmin >= 1:
        return empty
    # A tiny native trial overestimate terminates before any branching.
    a = cap*cap
    while a > lo:
        b = max(lo, rates.bottom_mass()**2 if a > rates.bottom_mass()**2 else
                rates.charm_mass()**2 if a > rates.charm_mass()**2 else lo)
        zm, z0 = m2_reduced/(m2_reduced+b), xp/xmax
        if z0 < zm:
            if state == "valence":
                f = lambda z: (1 + math.sqrt(z))/(1 - math.sqrt(z))
                overhead = 2*rates.CF*math.log(f(zm)/f(z0))
            else:
                den = max(1e-10, float(native.component(pdg, xp, a, state)[0]))
                g = max(0., float(native.xf(21, xp, a)[0]))
                overhead = (2*rates.CF*1.15*math.log((1-z0)/(1-zm))
                            + .5*1.35*(zm-z0)*g/den)
            if overhead < 1e-6:
                lo = max(lo, a)
                break
        a = b
    c = zmin / ((1-zmin)*m2_reduced)
    disc = 1 - 4*rates.TINY*c
    if disc <= 0:
        return empty
    r = 1 + math.sqrt(disc)
    lo, hi = max(lo, 2*rates.TINY/r), min(cap*cap, r/(2*c))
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
            logt, wt = rates.sinmap(math.log(left), math.log(right), n)
            ts = np.exp(logt)
            for t, w, alpha in zip(ts, wt, native.alpha(ts), strict=True):
                ulo, uhi = c*t, 1-rates.TINY/t
                if ulo >= uhi:
                    continue
                bounds = angular_knots(t, p, ulo, uhi, cuts)
                grid, weights = [], []
                for u0, u1 in zip(bounds, bounds[1:]):
                    um = (u0+u1)/2
                    cm, rm = p*um, math.sqrt(t*(1-um))
                    if cm+rm <= cuts[0] or abs(cm-rm) >= cuts[1]:
                        continue
                    x, wx = rates.sinmap(u0, u1, n)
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
                integrated += w*alpha*rates.CF/math.pi * np.dot(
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
    i = integrate_I(native, born, active, summary, meta, lower=floor*floor)
    f = (rates.integrate_F(native, radiator, partner, born["cap"], lower=floor*floor)
         if partner else dict(status="PASS_NO_TARGET_BUDGET", A=0., error=0., domain={}, values=[]))
    if not f["status"].startswith("PASS"):
        raise ArithmeticError(f"Native FSR first integral failed {f}")
    return dict(A=i["A"]+f["A"], error=i["error"]+f["error"], I=i["A"], F=f["A"],
                I_domain=i, F_domain=f["domain"], I_order=i["order"],
                F_order=f["values"][-1]["order"] if f["values"] else 0)


def matching_terms(native, draw, hard, born, active, summary, meta, first):
    """Supply the complete Born compensation from both accepted first-emission rates."""
    from generator.io.requests import term

    B, B_error = mp.mpf(hard["Born"]), mp.mpf(hard["Born_error"])
    den = draw["N"] * mp.mpf(draw["proposal_density"])
    full = joint_rate(native, born, active, summary, meta)
    A, error = mp.mpf(full["A"]), mp.mpf(full["error"])
    terms = [term("Born_times_actual_A", B * A / den,
                  (abs(B) * error + B_error * (abs(A) + error)) / den)]
    return terms, dict(full=full, first=first)
