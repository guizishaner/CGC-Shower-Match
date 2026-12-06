"""Calculate parton states, signed weights and shower requests."""

import math
import mpmath as mp
from collections import Counter
from decimal import Decimal as D, localcontext

from generator.config import root_s, root_s_decimal, settings
from generator.hard.coefficients import gluon_phase, matched_h
from generator.hard.common_fraction import Estimate
from generator.hard.physical_fraction import BornPoint, RealPoint
from generator.events.phase_space import local_region

P4 = ["E", "px", "py", "pz"]


def vector(r):
    return [D(str(r[k])) for k in P4]


def total(rows):
    return [sum((vector(r)[j] for r in rows), D(0)) for j in range(4)]


def empty_beam_support(real):
    """Certify an impossible pp remainder; an inconclusive bound returns None.

    The remainder must be a sum of future-directed on-shell four-vectors.
    Its energy must therefore be positive and its invariant nonnegative.
    Conservative binary64 rounding intervals keep near-boundary inputs out of
    this certificate. This condition does not alter the hard sampling density.
    """
    rows = [r for r in real if not r["origin"].startswith("remnant_")]
    if not rows:
        raise ValueError("The physical state must contain a hard parton")
    with localcontext() as ctx:
        ctx.prec = 90
        energy = root_s_decimal()
        vectors = [vector(r) for r in rows]
        if not all(v.is_finite() for p in vectors for v in p):
            raise ValueError("Nonfinite physical four-momentum")
        summed = [sum((p[j] for p in vectors), D(0)) for j in range(4)]
        remainder = [energy - summed[0], *(-v for v in summed[1:])]
        epsilon = D(2) ** -52
        operations = D(len(rows) + 4)
        gamma = operations * epsilon / (1 - operations * epsilon)
        radii = [gamma * (energy + sum(abs(p[j]) for p in vectors)) for j in range(4)]
        energy_upper = remainder[0] + radii[0]
        spatial_lower = [max(D(0), abs(v) - d) for v, d in zip(remainder[1:], radii[1:])]
        invariant_upper = energy_upper**2 - sum(v * v for v in spatial_lower)
        certificate = dict(
            condition="A sum of positive-energy on-shell unobserved particles must be future causal",
            remainder=[str(v) for v in remainder],
            component_radii=[str(v) for v in radii],
            energy_upper=str(energy_upper),
            invariant_upper_GeV2=str(invariant_upper),
            reason="nonpositive_energy" if energy_upper <= 0 else "spacelike_remainder",
        )
        if energy_upper <= 0 or invariant_upper < 0:
            return certificate
        return None


def term(channel, value, error=0):
    return dict(channel=channel, weight=mp.nstr(value, 110), error=mp.nstr(error, 110))


def born_from_state(b, pdg):
    with mp.workdps(110):
        energy = mp.mpf(str(root_s()))
        x = mp.mpf(b.x)
        px, py = map(mp.mpf, b.p)
        plus = energy * x
        pt = mp.sqrt(px * px + py * py)
        minus = pt * pt / plus
        xa = minus / energy
        upper = (
            mp.sqrt(x * xa * energy**2)
            if settings()["scales"]["Q_start_S"] == "sqrt_xp_xA_s"
            else pt
        )
        return dict(
            pdg=pdg,
            K=[float(px), float(py)],
            cap=float(upper),
            xp=float(x),
            xA=float(xa),
            E=float((plus + minus) / 2),
            pz=float((plus - minus) / 2),
        )


def physical_row(pdg, tags, b, owner=1):
    v = born_from_state(b, pdg)
    return dict(
        index=owner,
        name="g" if pdg == 21 else "q",
        pdg=pdg,
        col=tags[0],
        acol=tags[1],
        E=v["E"],
        px=v["K"][0],
        py=v["K"][1],
        pz=v["pz"],
        m=0,
        origin="hard",
        owner=owner,
        native_floor=settings()["scales"]["Q_stop_F_GeV"],
        LC_ordering_cap=v["cap"],
        production_qT=0,
        native_origin_upper=v["cap"],
    )


def prepared_gluon(b, flow):
    data = born_from_state(b, 21)
    tags, ports = [(503, 502), (503, 501)] if flow == 0 else [(501, 503), (502, 503)]
    row = physical_row(21, tags, b)
    meta = dict(
        ancestor=21,
        incoming_col=501,
        incoming_acol=502,
        target_col=ports[0],
        target_acol=ports[1],
        cap=data["cap"],
        kick_x=0,
        kick_y=0,
        companion=-1,
    )
    return dict(
        real=[row],
        meta=meta,
        xA=data["xA"],
        K=data["K"],
    )


def h_classes(pdf, pdg, x, cap):
    scale = max(float(cap * cap), pdf.member.q2Min)
    q = float(pdf.member.xfxQ2(pdg, float(x), scale))
    anti = float(pdf.member.xfxQ2(-pdg, float(x), scale))
    valence = max(0, q - anti) if pdg in (1, 2) else 0.0
    sea = max(0, anti if pdg in (1, 2) else q)
    den = mp.mpf(valence) + mp.mpf(sea)
    pv = mp.mpf(valence) / den if den else mp.mpf(0)
    return [(-3, pv), (-2, 1 - pv)]


def h_start_scale(r):
    """Shower start scale of a real-emission point, as selected by scales.Q_start_H."""
    x1, x2 = mp.mpf(r.x1), mp.mpf(r.x2)
    z = x1 / (x1 + x2)
    p1, p2 = tuple(map(mp.mpf, r.p1)), tuple(map(mp.mpf, r.p2))
    relative = tuple((1 - z) * a - z * b for a, b in zip(p1, p2))
    cap = float(mp.sqrt(mp.fsum(v * v for v in relative) / (z * (1 - z))))
    if settings()["scales"]["Q_start_H"] == "sqrt_xp_xA_s":
        cap = float(
            mp.sqrt((x1 + x2) * (mp.fsum(v * v for v in p1) / x1 + mp.fsum(v * v for v in p2) / x2))
        )
    return cap


def prepared_H(r, pdg, companion):
    """Real-emission partons, colour graph and shower metadata of one H point and companion class."""
    x1, x2 = mp.mpf(r.x1), mp.mpf(r.x2)
    p1, p2 = tuple(map(mp.mpf, r.p1)), tuple(map(mp.mpf, r.p2))
    cap = h_start_scale(r)
    graph = dict(incoming=[503, 0], target=[501, 503], q=[502, 0], g=[501, 502])
    if pdg < 0:
        graph = {k: list(reversed(v)) for k, v in graph.items()}
    real = [
        physical_row(pdg, graph["q"], BornPoint(r.x1, r.p1)),
        physical_row(21, graph["g"], BornPoint(r.x2, r.p2), 2),
    ]
    for row in real:
        row.update(LC_ordering_cap=cap, native_origin_upper=cap)
    K = [float(a + b) for a, b in zip(p1, p2)]
    xa = float((mp.fsum(v * v for v in p1) / x1 + mp.fsum(v * v for v in p2) / x2) / root_s() ** 2)
    meta = dict(
        ancestor=pdg,
        incoming_col=graph["incoming"][0],
        incoming_acol=graph["incoming"][1],
        target_col=graph["target"][0],
        target_acol=graph["target"][1],
        cap=cap,
        kick_x=0,
        kick_y=0,
        companion=companion,
    )
    return dict(real=real, meta=meta, xA=xa, K=K)


def real_point(p):
    return RealPoint(mp.mpf(p["x1"]), mp.mpf(p["x2"]),
                     tuple(map(mp.mpf, p["p1"])), tuple(map(mp.mpf, p["p2"])))


def hard_requests(r, pdg, pdf, weight, error, *, channel, prefix="H"):
    """Use one H colour and shower prescription for real and counter events."""
    cap = h_start_scale(r)
    xp = mp.mpf(r.x1) + mp.mpf(r.x2)
    for companion, probability in h_classes(pdf, pdg, xp, cap):
        if probability == 0:
            continue
        prepared = prepared_H(r, pdg, companion)
        yield dict(
            key=f"{prefix}_class{companion}",
            kind="H",
            prepared=prepared,
            terms=[term(channel, probability * weight, probability * error)],
            class_probability=str(probability),
        )


def quark_input(born, pdg):
    hard = physical_row(pdg, (0, 0), born)
    return dict(real=[hard], meta=dict(cap=hard["native_origin_upper"], companion=0))


MASS = 0.33


MOMENTUM = 0.01


ENERGY = math.hypot(MASS, MOMENTUM)


BEAM_TAGS = (501, 502)


class FixedFakeBudgetError(ArithmeticError):
    """An otherwise physical hard draw has no inclusive budget for the fixed endpoints."""


def lightcone(e, x, y, z):
    return e + z, e - z, x, y


def remaining_components(rows):
    e, x, y, z = total(rows)
    return root_s_decimal() - e - z, root_s_decimal() - e + z, -x, -y


def positive_budget(p, m, x, y):
    return p > 0 and m > 0 and p * m > x * x + y * y


def remaining(rows):
    p, m, x, y = remaining_components(rows)
    if not positive_budget(p, m, x, y):
        raise ArithmeticError("Fake endpoints or shower exhaust the inclusive beam four-momentum")
    return p, m, x, y


def row(index, origin, pdg, col, acol, four, mass, owner=0):
    return dict(index=index, name=f"{origin}_{index}", origin=origin, owner=owner,
                pdg=pdg, col=col, acol=acol, m=mass, **dict(zip(P4, four)),
                native_floor=0, LC_ordering_cap=0, production_qT=0, native_origin_upper=0)


def budget_rows(rows, *, target_port=(0, 0)):
    """Decompose the future unobserved remainder into two massless ledger rows.

    Historical remnant_* labels are retained for saved-record compatibility.
    These colourless budget rows never enter Lund or a remnant sampler."""
    with localcontext() as ctx:
        ctx.prec = 90
        p, m, x, y = remaining(rows)
        tp = (x * x + y * y) / m
        return [row(len(rows) + 1, "remnant_projectile", 22, 0, 0,
                    ((p - tp) / 2, D(0), D(0), (p - tp) / 2), 0),
                row(len(rows) + 2, "remnant_target", 22, *target_port,
                    ((tp + m) / 2, x, y, (tp - m) / 2), 0)]


def assert_shell(rows):
    with localcontext() as ctx:
        ctx.prec = 80
        error = D(0)
        for p in rows:
            e, x, y, z = [D(str(p[k])) for k in P4]
            m = D(str(p["m"]))
            if e <= 0 or m < 0:
                raise ArithmeticError("Invalid final momentum or signed mass")
            error = max(error, abs(e * e - x * x - y * y - z * z - m * m) / max(D(1), e * e))
        if error > D("1e-12"):
            raise ArithmeticError(f"Mass-shell residual {error}")
        return float(error)


def totals_gate(rows):
    with localcontext() as ctx:
        ctx.prec = 80
        sums = total(rows)
        sums[0] -= root_s_decimal()
        closure = max(map(abs, sums)) / root_s_decimal()
        if closure > D("1e-12"):
            raise ArithmeticError(f"Full-event four-vector closure residual {closure}")
        return float(closure), assert_shell(rows)


def counts_of_colours(rows):
    return tuple(Counter(int(r[field]) for r in rows if int(r[field])) for field in ("col", "acol"))


def outgoing_gap(rows, incoming):
    c, a = counts_of_colours(rows)
    if any(n != 1 for n in (*c.values(), *a.values())):
        raise ArithmeticError("A colour label was reused on one side of the final-state graph")
    if set(c) - set(a) != ({int(incoming["incoming_col"])} - {0}):
        raise ArithmeticError("Outgoing open colours disagree with the final beam ancestor")
    if set(a) - set(c) != ({int(incoming["incoming_acol"])} - {0}):
        raise ArithmeticError("Outgoing open anticolours disagree with the final beam ancestor")


def sector(p):
    if p["origin"] in ("hard", "fake_endpoint"):
        return p["owner"]
    return 0


def assert_strings(rows):
    c, a = counts_of_colours(rows)
    if c != a or any(n != 1 for n in c.values()):
        raise ArithmeticError("Lund input must have exactly one colour and anticolour per tag")
    colour = {int(p["col"]): p for p in rows if int(p["col"])}
    anticolour = {int(p["acol"]): p for p in rows if int(p["acol"])}
    if any(str(sector(colour[k])) != str(sector(anticolour[k])) for k in colour):
        raise ArithmeticError("An emitted parton connected two previously independent string sectors")


def longitudinal_boost(rows, scale):
    if scale == 1:
        return rows
    result = []
    for p in rows:
        es, zs = D(str(p["E"])), D(str(p["pz"]))
        plus, minus = scale * (es + zs), (es - zs) / scale
        result.append(dict(p, E=(plus + minus) / 2, pz=(plus - minus) / 2))
    return result


def beam_rows(index, colour, anticolour, ancestor, *, sealing, scale=D(1)):
    origin = "beam_end" if sealing else "beam_recoil"
    vector = (ENERGY, 0., 0., MOMENTUM if sealing else -MOMENTUM)
    flavour = abs(int(ancestor)) if 1 <= abs(int(ancestor)) <= 5 else 2
    rows = []
    for sign, tag in ((1, int(colour)), (-1, int(anticolour))):
        if tag:
            pdg = -flavour * sign if sealing else flavour * sign
            rows.append(row(index + len(rows), origin, pdg, tag if pdg > 0 else 0,
                            tag if pdg < 0 else 0, vector, MASS))
    return longitudinal_boost(rows, scale)


def close_beam(rows, meta):
    return beam_rows(len(rows) + 1, meta["incoming_col"], meta["incoming_acol"], meta["ancestor"], sealing=True,
                     scale=D(str(meta.get("fake_lc_scale", 1))))


def single_quark_target_recoiler(hard, active, closing):
    """Expose a lightlike slice of the target budget to the native FSR dipole."""
    with localcontext() as ctx:
        ctx.prec = 70
        rp, rm, rx, ry = remaining(active + closing)
        available = rm - (rx*rx + ry*ry) / rp
        x_max = D(str(settings()["target"]["gbw"]["x_start"]))
        hard_minus = lightcone(*total(hard))[1]
        # Leave a numerical gap to the inclusive budget boundary.
        minus = min(x_max * root_s_decimal() - hard_minus,
                    available - D("1e-12") * root_s_decimal())
        if minus <= 0:
            return None
        half = minus / 2
        return row(len(active) + 1, "target_fsr", 22, 0, 0,
                   (half, D(0), D(0), -half), 0)


def hard_strings(hard):
    """Close every hard quark with its conjugate and every hard gluon with a u pair."""
    real = [p.copy() for p in hard]
    endpoints = []
    tag = 504
    for p in real:
        pdg = int(p["pdg"])
        spatial = [float(p[key]) for key in P4[1:]]
        factor = MOMENTUM / math.hypot(*spatial)
        if pdg == 21:
            p.update(col=tag, acol=tag + 1)
            ends = [(2, tag + 1, 0), (-2, 0, tag)]
            factor = -factor
            tag += 2
        elif 1 <= abs(pdg) <= 5:
            p.update(col=tag if pdg > 0 else 0, acol=tag if pdg < 0 else 0)
            ends = [(-pdg, p["acol"], p["col"])]
            tag += 1
        else:
            raise ValueError(f"Unknown hard string root {pdg}")
        four = (ENERGY, *(factor * value for value in spatial))
        for pid, colour, anticolour in ends:
            endpoints.append(row(len(real) + len(endpoints) + 1, "fake_endpoint",
                                 pid, colour, anticolour, four, MASS, p["owner"]))
    assert_strings(real + endpoints)
    return real, endpoints


def begin(hard, incoming):
    real, hard_ends = hard_strings(hard)
    col = BEAM_TAGS[0] if incoming > 0 else 0
    acol = BEAM_TAGS[1] if incoming == 21 else BEAM_TAGS[0] if incoming < 0 else 0
    recoil = beam_rows(len(real) + len(hard_ends) + 1, col, acol, incoming, sealing=False)
    meta = dict(ancestor=incoming, incoming_col=col, incoming_acol=acol, target_col=0, target_acol=0)
    meta["fake_lc_scale"] = D(1)
    active = real + hard_ends + recoil
    reserved = close_beam(active, meta)
    fixed_budget(active + reserved)
    if len(real) == 1:
        target = single_quark_target_recoiler(real, active, reserved)
        if target is not None:
            active.append(target)
    outgoing_gap(active, meta)
    # This count also guards against repeated indices when registering native daughters.
    if [r["index"] for r in active] != list(range(1, len(active) + 1)):
        raise ArithmeticError("Nonconsecutive starting fake endpoint rows")
    return active, meta


def fixed_budget(rows):
    if not positive_budget(*remaining_components(rows)):
        raise FixedFakeBudgetError("The nominal fake endpoints exhaust the inclusive beam budget")


def visible_strings(state, ancestor):
    """Keep the strings rooted at physical partons and close exposed projectile colours."""
    outgoing_gap(state, ancestor)
    tags = {(field, int(p[field])): i for i, p in enumerate(state)
            for field in ("col", "acol") if int(p[field])}
    pending = [i for i, p in enumerate(state) if p["origin"] in ("hard", "large_ISR")]
    retained = set(pending)
    while pending:
        particle = state[pending.pop()]
        for field, opposite in (("col", "acol"), ("acol", "col")):
            neighbour = tags.get((opposite, int(particle[field])))
            if neighbour is not None and neighbour not in retained:
                pending.append(neighbour)
                retained.add(neighbour)
    visible = [dict(state[i], index=j) for j, i in enumerate(sorted(retained), 1)]
    col, acol = int(ancestor["incoming_col"]), int(ancestor["incoming_acol"])
    visible += close_beam(visible, dict(ancestor,
                          incoming_col=col if tags.get(("col", col)) in retained else 0,
                          incoming_acol=acol if tags.get(("acol", acol)) in retained else 0))
    assert_strings(visible)
    return visible


def short_string_bound(visible, measurement):
    """Bound the counts of a response refused by the short-string mass threshold."""
    p_plus, p_minus, _, _ = map(float, lightcone(*total(visible)))
    p_plus += 1e-9
    p_minus += 1e-9
    eta_lo, eta_hi = measurement["eta"]
    plus_per_pt, minus_per_pt = math.exp(eta_lo), math.exp(-eta_hi)

    def count(pt, plus=p_plus, minus=p_minus):
        return max(0, math.floor(min(plus / (pt * plus_per_pt), minus / (pt * minus_per_pt))))

    tr, ass = measurement["trigger_pt"][0], measurement["associate_pt"][0]
    nt, na = count(tr), count(ass)
    pairs = max(n * count(ass, p_plus - n * tr * plus_per_pt, p_minus - n * tr * minus_per_pt)
                for n in range(nt + 1))
    edges = measurement["single_pt_edges_GeV"]
    forward = [nt, na, pairs] + [pairs] * 24 + [count(pt) for pt in edges[:-1]]
    charged = math.floor((p_plus + p_minus) / (2 * 0.139))
    # Every stable charged hadron in the event has at least the charged-pion mass.
    return forward + [charged] * (len(measurement["eta_edges"]) + 3)


def requests(draw, pdf, config, tables, evaluated, subtraction=None):
    """Return shower requests and hard coefficients without writing run files.

    A Born draw produces a quark request and a matched gluon request. A real
    draw produces the matched pair requests and a finite quark compensator.
    Every weight includes the draw count and proposal-density normalization.
    """
    normalization = mp.mpf(draw["N"]) * mp.mpf(draw["proposal_density"])
    assert normalization > 0
    target_X, coefficient = evaluated
    hard = dict(scheme=tables.scheme, target_X=str(target_X), hard_source="table")
    if coefficient is None:
        return [], dict(hard, support_zero=True)

    if draw["category"] == "B":
        point = draw["point"]
        born_point = BornPoint(point["x"], tuple(point["p"]))
        hard.update(
            Born=str(coefficient["Born"]),
            Born_error=str(coefficient["Born_error"]),
            Nq=dict(value=str(coefficient["Nq"].value), error=str(coefficient["Nq"].error)),
            Ng=dict(value=str(coefficient["Ng"].value), error=str(coefficient["Ng"].error)),
            CDR_finite_retained=True,
        )
        quark = dict(
            key="Sq_born",
            kind="Sq",
            born=born_from_state(born_point, draw["pdg"]),
            prepared=quark_input(born_point, draw["pdg"]),
            terms=[term("Nq_baseline", coefficient["Nq"].value / normalization,
                        coefficient["Nq"].error / normalization)],
        )

        gluon, gluon_normalization, low = gluon_phase(draw, config)
        projection = tables.gluon_projection(draw["pdg"])
        pt, x = math.hypot(*gluon.p), float(gluon.x)
        before = projection.integrate(pt, x, 8)
        integral, radius = projection.integrate(pt, x, 16, numeric=True)
        ng = Estimate(0) if low else coefficient["Ng"]
        net = ng.value - integral
        numerical = ng.error + abs(integral - before) + radius
        gluon_request = dict(
            key="Sg_matched", kind="Sg", prepared=prepared_gluon(gluon, 0),
            terms=[term("Sg_matching", net / gluon_normalization, numerical / gluon_normalization)],
        )
        hard["gluon_projection"] = dict(
            low_strip=low, integral=integral, order_shift=integral-before,
            geometry_error=radius, coefficient=str(net),
        )
        return [quark, gluon_request], hard

    pair = real_point(draw["point"])
    local = local_region(pair)
    if local != (subtraction is not None):
        raise ValueError("Native counters are required exactly inside the local region")
    if subtraction is None:
        subtraction = dict(I=Estimate(0), F=Estimate(0))
    matched = matched_h(coefficient, subtraction.values())
    hard.update(
        H=dict(value=str(coefficient.value), error=str(coefficient.error)),
        H_matching=dict(value=str(matched.value), error=str(matched.error)),
        D_ISR=str(subtraction["I"].value),
        D_FSR=str(subtraction["F"].value),
        local_MC_counter=local,
        complete_H_gate=bool(
            coefficient.error <= mp.mpf(str(config["numerics"]["event_relative"]))
            * abs(coefficient.value)
        ),
        finite_S_compensators=True,
    )
    states = list(hard_requests(
        pair, draw["pdg"], pdf, matched.value / normalization, matched.error / normalization,
        channel="H_matching",
    ))
    states.append(
        dict(
            key="finite_Sq",
            kind="Sq_finite_compensator",
            prepared=quark_input(BornPoint(pair.x1, pair.p1), draw["pdg"]),
            terms=[term("H_to_Sq_finite", -coefficient.value / normalization,
                        coefficient.error / normalization)],
            Born_order=0,
        )
    )
    return states, hard
