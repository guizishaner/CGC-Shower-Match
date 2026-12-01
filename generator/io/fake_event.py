"""Assign fake colours and momenta and check the isolated shower and Lund event."""

from collections import Counter
from decimal import Decimal as D, localcontext
import math

from generator.analysis.observables import counts, read_fragment
from generator.io import chain
from generator.io.physical import P4, total
from generator.runtime import root_s_decimal, settings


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


def run_pb(native, hard_original, prepared, active, meta, folder, plan, seed):
    """Use production PB recoil with two colourless-inclusive momentum budgets."""
    folder.mkdir()
    reserved = active[len(hard_original):] + close_beam(active, meta)
    e, x, y, z = total(reserved)
    hold = row(3, "reserved_fake_momenta", 22, 0, 0, (e, x, y, z),
               (e * e - x * x - y * y - z * z).sqrt())
    hard = [dict(p, recoil_group="hard_descendants") for p in hard_original]
    frozen = hard + [dict(hold, recoil_group="fixed")]
    cols, acols = counts_of_colours(hard)
    ports = (next(iter(set(acols) - set(cols)), 0), next(iter(set(cols) - set(acols)), 0))
    budget = budget_rows(frozen, target_port=ports)
    check_rows = frozen + [dict(r, recoil_group="budget") for r in budget]
    totals_gate(check_rows)
    path = folder / "INPUT.tsv"
    chain.table(path, check_rows, chain.FIELDS + ["recoil_group"])
    pmeta = folder / "PB_META.txt"
    original_meta = prepared["meta"]
    cap = original_meta["cap"]
    pmeta.write_text(" ".join(map(str, ("case", seed + 30, prepared["xA"], *prepared["K"],
                                       cap, cap, original_meta["target_col"], original_meta["target_acol"]))) + "\n")
    pb = folder / "PB"
    pb.mkdir()
    chain.call_pb([native / "pb_recoil", path, pmeta, plan["parameters"], pb, "full"], folder / "PB.log")
    result = chain.tab(pb / "ACTIVE.tsv")
    closure, shell = totals_gate(result)
    moved = [r for r in result if r["origin"] == "hard"]
    radiated = [r for r in result if r["origin"] == "PB_real"]
    if len(moved) != len(hard) or len(radiated) != int(chain.kv(pb / "summary.tsv")["PB_count"]):
        raise ArithmeticError("Incomplete PB momentum ledger")
    delta = [float(n - v) for n, v in zip(total(moved), total(hard))]
    rad = list(map(float, total(radiated)))
    if max(abs(delta[1] + rad[1]), abs(delta[2] + rad[2]), abs(delta[3])) > 1e-9:
        raise ArithmeticError("PB did not transfer exactly its measured common transverse recoil")
    a, b = total(hard), total(moved)
    m2 = lambda v: v[0] ** 2 - sum(p * p for p in v[1:])
    if abs(m2(a) - m2(b)) > D("1e-11") * max(D(1), a[0] ** 2, b[0] ** 2):
        raise ArithmeticError("PB changed the hard-pair invariant mass")
    for target, vector in zip(active, moved):
        target.update({k: vector[k] for k in P4})
    # The PB partons consume beam momentum. The native shower sees only the recoiled pair and fakes.
    return radiated, dict(PB_count=len(radiated), PB_closure=closure, PB_shell=shell,
                          PB_kick_GeV=math.hypot(rad[1], rad[2]))


def shower_inputs(folder, active, meta, radiated, cap, companion):
    folder.mkdir()
    data = folder / "ACTIVE.tsv"
    chain.table(data, active, chain.FIELDS)
    other_p, other_m, other_x, other_y = lightcone(*total(radiated))
    initial_plus = sum((D(str(p["E"])) + D(str(p["pz"])) for p in active if p["origin"] == "hard"), D(0))
    # After H-only PB the same calculation used by production supplies the post-boost x_p.
    if "projectile_plus" in meta:
        initial_plus = D(str(meta["projectile_plus"]))
    closing = close_beam(active, meta)
    remaining(active + closing + radiated)
    state = dict(meta, cap=cap, companion=companion, projectile_plus=initial_plus, kick_x=0, kick_y=0,
                 unobserved_plus=other_p, unobserved_minus=other_m, unobserved_x=other_x, unobserved_y=other_y,
                 endpoint_energy=closing[0]["E"], endpoint_pz=closing[0]["pz"], probe_floor=0.)
    metadata = folder / "META.tsv"
    chain.table(metadata, [state])
    threshold = folder / "PROFILES.tsv"
    chain.table(threshold, [dict(pdg=i, threshold=0.) for i in [21, *range(1, 6), *range(-5, 0)]])
    return data, metadata, threshold, state


def evolve(native, inputs, folder, plan, seed, mode, *, floor=0., force=None):
    folder.mkdir()
    data, meta, threshold, state = inputs
    if floor or force is not None:
        meta = folder / "PROBE_META.tsv"
        chain.table(meta, [dict(state, probe_floor=floor, companion=force if force is not None else state["companion"])])
    env = plan["environment"]
    chain.call([native / "native_if", data, meta, "ORIGINAL_SEED", threshold, folder, seed,
                env["PYTHIA8DATA"], env["LHAPDF_DATA_PATH"], mode, plan["parameters"]], folder / "native.log")
    return chain.kv(folder / "summary.tsv")


def first_step(folder):
    committed = [r for r in chain.tab(folder / "clocks.tsv") if r["committed"] == "1"]
    if not committed:
        return "NONE", 0.
    return committed[0]["family"], float(committed[0]["scale"])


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


def primordial(native, visible, radiated, folder, plan, seed):
    """Apply a single projectile kick to the physical H shower system."""
    ledger = [dict(p, index=i, origin="fake_budget")
              if p["origin"] in ("beam_recoil", "beam_end", "fake_endpoint") else dict(p, index=i)
              for i, p in enumerate(visible + radiated, 1)]
    event = ledger + budget_rows(ledger)
    totals_gate(event)
    pinput = folder / "PRIMORDIAL_INPUT.tsv"
    chain.table(pinput, event, chain.FIELDS)
    prim = folder / "primordial"
    prim.mkdir()
    xml = plan["environment"]["PYTHIA8DATA"]
    chain.call([native / "endstage", pinput, plan["fragmentation"], prim, seed + 50, xml, "primordial-fake"],
               prim / "native.log")
    boosted = chain.tab(prim / "ACTIVE.tsv")
    totals_gate(boosted)
    roots = [dict(p, origin=root["origin"]) for p, root in zip(boosted[:len(visible)], visible, strict=True)]
    return roots, boosted[len(visible):]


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


def gluon_fsr(native, visible, folder, plan, seed):
    """Evolve the observed gluon and its descendants on its closed string."""
    folder.mkdir()
    source = folder / "partons.tsv"
    chain.table(source, [dict(p, case="gluon", seed=seed) for p in visible],
                chain.FIELDS + ["case", "seed"])
    chain.call([native / "gluon_fsr", source, plan["parameters"], folder,
                plan["environment"]["PYTHIA8DATA"]], folder / "native.log")
    result, = chain.tab(folder / "summary.tsv")
    count = int(result["accepted_F"])
    return (chain.tab(folder / "gluon.tsv") if count else visible), count


def fragment(native, visible, unobserved, folder, plan, seed, history):
    assert_strings(visible)
    totals_gate(visible + unobserved)
    source = folder / "LUND_INPUT.tsv"
    chain.table(source, visible, chain.FIELDS)
    xml = plan["environment"]["PYTHIA8DATA"]
    records = []
    for rep in range(plan["fragments"]):
        lund = folder / f"fragment_{rep:02}"
        lund.mkdir()
        log = lund / "native.log"
        try:
            chain.call([native / "endstage", source, plan["fragmentation"], lund,
                        seed + 60 + rep, xml, "fragment-fake"], log)
        except RuntimeError:
            if "no 1- or 2-body state found above mass threshold" not in log.read_text(errors="replace"):
                raise
            measurement = plan["measurement"]
            records.append(dict(history=history, rep=rep, counts=counts([], measurement),
                                physical=None, numerical=None, source=None,
                                kind="LUND_THRESHOLD", observable_upper=short_string_bound(visible, measurement)))
            continue
        observed, physical, numerical = read_fragment(lund, plan["measurement"])
        finals = [r for r in chain.tab(lund / "full_event.tsv") if r["final"] == "1"]
        closure, shell = totals_gate(finals + unobserved)
        physical.update(closure=max(float(physical["closure"]), closure),
                        shell=max(float(physical["shell"]), shell))
        if max(physical["closure"], physical["shell"]) > 1e-12:
            raise ArithmeticError("Lund failed the four-vector or mass-shell check")
        records.append(dict(history=history, rep=rep, counts=observed, physical=physical,
                            numerical=numerical, source=str(lund / "full_event.tsv")))
    return records
