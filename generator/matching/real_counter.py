"""Evaluate the native MC counterterm in the real-emission dy d2p measure."""

import math

import mpmath as mp

from generator.hard.confirmed import BornPoint, Estimate, local_counter
from generator.hard.lookup import TableCoverageError, TablePrecisionError
from generator.io import fake_event, requests
from generator.io.physical import empty_beam_support, total
from generator.matching import first_rates as rates
from generator.runtime import root_s, settings

from .real_kinematics import fsr_parent, inverse_f, inverse_i, lightfront, norm


def born_rows(p, pdg):
    pt = norm(p[1:3])
    low, high = settings()["sampling"].get("hard_pt_GeV", (0., math.inf))
    plus, minus = lightfront(p)
    x, xb = plus / root_s(), minus / root_s()
    if not (low <= pt <= high and 0 < x < 1 and 0 < xb <= settings()["target"]["gbw"]["x_start"]):
        return None
    b = BornPoint(mp.mpf(str(x)), tuple(mp.mpf(str(v)) for v in p[1:3]))
    real = requests.quark_input(b, pdg)["real"]
    if empty_beam_support(real) is not None:
        return None
    try:
        active, meta = fake_event.begin(real, pdg)
    except fake_event.FixedFakeBudgetError:
        return None
    return b, requests.born_from_state(b, pdg), active, meta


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
    return float(provider.alpha(t)[0]) * rates.CF * accept / (2 * math.pi**2 * t * (1 - z))


def isr_accepted(provider, born, active, meta, summary, history, emitted):
    t, z = history.t, history.z
    pt = float(norm(emitted[1:3]))
    cap, xp, pdg = (born[k] for k in ("cap", "xp", "pdg"))
    low = rates.floor_I()
    if not low <= t <= cap**2 or not math.sqrt(low) <= pt <= cap:
        return False
    p = born["K"]
    reduced = p[0]**2 + p[1]**2
    u = t*z / (reduced * (1-z))
    if not (0 < u < 1 and t*(1-u) >= rates.TINY):
        return False
    ap, am, tx, ty = map(float, fake_event.lightcone(*total(active)))
    endpoint, = fake_event.close_beam(active, meta)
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
        b = max(low, rates.bottom_mass()**2 if a > rates.bottom_mass()**2 else
                rates.charm_mass()**2 if a > rates.charm_mass()**2 else low)
        zm, z0 = reduced / (reduced + b), xp / xmax
        if z0 < zm:
            if state == "valence":
                f = lambda zz: (1 + math.sqrt(zz)) / (1 - math.sqrt(zz))
                overhead = 2 * rates.CF * math.log(f(zm) / f(z0))
            else:
                den = max(1e-10, float(provider.component(pdg, xp, a, state)[0]))
                g = max(0., float(provider.xf(21, xp, a)[0]))
                overhead = (2 * rates.CF * 1.15 * math.log((1-z0) / (1-zm))
                            + .5 * 1.35 * (zm-z0) * g / den)
            if overhead < 1e-6:
                return t >= a
        a = b
    return True


def fsr_rate(provider, t, z):
    return float(provider.alpha(t, ff=True)[0]) * rates.CF * (1 + z*z) / (4 * math.pi**2 * t * (1-z))


def fsr_accepted(born, history):
    t, z, s = history.t, history.z, history.dipole2
    top = min(born["cap"]**2, s / 4)
    if not rates.floor_F() <= t <= top:
        return False
    return z*(1-z) >= math.sqrt(t / s) - t / s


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


def counters(q, g, pdg, tables, pdf, provider, native, plan, folder, seed):
    """Sum every accepted Born ISR and FSR inverse in the certified archive window."""
    family_terms = {"I": Estimate(0), "F": Estimate(0)}
    fi = inverse_i(q, g)
    if fi is not None:
        data = born_rows(fi.born, pdg)
        if data is not None:
            _, born, active, meta = data
            if (rates.floor_I() <= fi.t <= born["cap"]**2
                    and math.sqrt(rates.floor_I()) <= norm(g[1:3]) <= born["cap"]):
                b, be = born_value(tables, fi, pdg)
                inputs = fake_event.shower_inputs(folder / "isr-input", active, meta, [], born["cap"], 0)
                total_rate = 0.0
                for cls, probability in requests.h_classes(pdf, pdg, born["xp"], born["cap"]):
                    if not probability:
                        continue
                    summary = fake_event.evolve(native, inputs, folder / f"class-{cls}", plan, seed, "class_only", force=cls)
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
