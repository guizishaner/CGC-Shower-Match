"""Form matched real and Born requests and evolve their signed responses."""

from ..runtime import root_s, settings
from pathlib import Path
import json
import math
from functools import lru_cache

import mpmath as mp
from generator.hard.confirmed import (
    BornPoint,
    Estimate,
    RealPoint,
    matched_h,
)
from generator.matching.first_rates import Native
from generator.sampling.seeds import shower_seeds
from generator.matching.hard_recoil import matching_terms
from generator.analysis.observables import counts
from . import chain, fake_event
from .physical import empty_beam_support

read = lambda p: json.loads(Path(p).read_bytes())


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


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


def prepared_H(r, pdg, companion):
    x1, x2 = mp.mpf(r.x1), mp.mpf(r.x2)
    z = x1 / (x1 + x2)
    p1, p2 = tuple(map(mp.mpf, r.p1)), tuple(map(mp.mpf, r.p2))
    relative = tuple((1 - z) * a - z * b for a, b in zip(p1, p2))
    cap = float(mp.sqrt(mp.fsum(v * v for v in relative) / (z * (1 - z))))
    if settings()["scales"]["Q_start_H"] == "sqrt_xp_xA_s":
        cap = float(
            mp.sqrt((x1 + x2) * (mp.fsum(v * v for v in p1) / x1 + mp.fsum(v * v for v in p2) / x2))
        )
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
    return (
        dict(
            real=real,
            meta=meta,
            xA=xa,
            K=K,
        ),
        cap,
    )


def real_point(p):
    return RealPoint(mp.mpf(p["x1"]), mp.mpf(p["x2"]),
                     tuple(map(mp.mpf, p["p1"])), tuple(map(mp.mpf, p["p2"])))


def hard_requests(r, pdg, pdf, weight, error, *, channel, prefix="H"):
    """Use one H colour and shower prescription for real and counter events."""
    _, cap = prepared_H(r, pdg, -2)
    xp = mp.mpf(r.x1) + mp.mpf(r.x2)
    for companion, probability in h_classes(pdf, pdg, xp, cap):
        if probability == 0:
            continue
        prepared, _ = prepared_H(r, pdg, companion)
        yield dict(
            key=f"{prefix}_class{companion}",
            kind="H",
            prepared=prepared,
            terms=[term(channel, probability * weight, probability * error)],
            class_probability=str(probability),
        )


def requests(draw, pdf, cfg, plan, out, tables):
    den = mp.mpf(draw["N"]) * mp.mpf(draw["proposal_density"])
    assert den > 0
    records = []
    target_X, coefficient = tables.evaluate(draw)
    hard = dict(scheme=tables.scheme, target_X=str(target_X), hard_source="table")
    if coefficient is None:
        return [], dict(hard, support_zero=True)
    if draw["category"] == "B":
        p = draw["point"]
        b = BornPoint(p["x"], tuple(p["p"]))
        inc = coefficient
        hard.update(
            Born=str(inc["Born"]),
            Born_error=str(inc["Born_error"]),
            Nq=dict(value=str(inc["Nq"].value), error=str(inc["Nq"].error)),
            Ng=dict(value=str(inc["Ng"].value), error=str(inc["Ng"].error)),
            CDR_finite_retained=True,
        )
        save(out / "HARD.json", hard)
        born = born_from_state(b, draw["pdg"])
        prepared = quark_input(b, draw["pdg"])
        terms = [term("Nq_baseline", inc["Nq"].value / den, inc["Nq"].error / den)]
        records.append(
            dict(
                key="Sq_born",
                kind="Sq",
                born=born,
                prepared=prepared,
                terms=terms,
            )
        )
        from generator.hard.gluon_projection import gluon_phase

        gluon, gluon_den, low = gluon_phase(draw, cfg)
        projection = tables.gluon_projection(draw["pdg"])
        pt, x = math.hypot(*gluon.p), float(gluon.x)
        before = projection.integrate(pt, x, 8)
        integral, radius = projection.integrate(pt, x, 16, numeric=True)
        ng = Estimate(0) if low else inc["Ng"]
        net = ng.value - integral
        numerical = ng.error + abs(integral - before) + radius
        records.append(dict(key="Sg_matched", kind="Sg", prepared=prepared_gluon(gluon, 0),
                            terms=[term("Sg_matching", net / gluon_den, numerical / gluon_den)]))
        hard["gluon_projection"] = dict(low_strip=low, integral=integral, order_shift=integral-before,
                                         geometry_error=radius, coefficient=str(net))
    else:
        from generator.matching.real_counter import counters, local_region
        from generator.matching.real_kinematics import on_shell, vector

        r = real_point(draw["point"])
        h = coefficient
        local = local_region(r)
        subtraction = dict(I=Estimate(0), F=Estimate(0))
        if local:
            prepared, _ = prepared_H(r, draw["pdg"], -2)
            q, g = (on_shell(vector(row)) for row in prepared["real"])
            native = Path(plan["transport_binaries"]["native_if"]["path"]).parent
            provider = rate_provider(str(Path(plan["rate_parent"]) / "first_rates.so"),
                                     plan["environment"]["LHAPDF_DATA_PATH"])
            inverse = out / "inverse"
            inverse.mkdir()
            subtraction = counters(q, g, draw["pdg"], tables, pdf, provider, native, plan,
                                   inverse, draw["native_seed"])
        matched = matched_h(h, subtraction.values())
        hard.update(
            H=dict(value=str(h.value), error=str(h.error)),
            H_matching=dict(value=str(matched.value), error=str(matched.error)),
            D_ISR=str(subtraction["I"].value),
            D_FSR=str(subtraction["F"].value),
            local_MC_counter=local,
            complete_H_gate=bool(h.error <= mp.mpf(str(cfg["numerics"]["event_relative"])) * abs(h.value)),
            finite_S_compensators=True,
        )
        save(out / "HARD.json", hard)
        records.extend(hard_requests(r, draw["pdg"], pdf, matched.value / den, matched.error / den,
                                     channel="H_matching"))
        bq = BornPoint(r.x1, r.p1)
        prepared = quark_input(bq, draw["pdg"])
        records.append(
            dict(
                key="finite_Sq",
                kind="Sq_finite_compensator",
                prepared=prepared,
                terms=[term("H_to_Sq_finite", -h.value / den, h.error / den)],
                Born_order=0,
            )
        )
    return records, hard


def quark_input(born, pdg):
    hard = physical_row(pdg, (0, 0), born)
    return dict(real=[hard], meta=dict(cap=hard["native_origin_upper"], companion=0))


@lru_cache(maxsize=2)
def rate_provider(library, pdf_data):
    return Native(library, pdf_data)


def accepted_pair(folder, pdg, native_root_s):
    """Read the real partons at the first accepted branch of the Born shower."""
    from generator.matching.real_kinematics import on_shell, projected_pair, vector

    final = [row for row in chain.tab(folder / "accepted_1.tsv") if row["final"] == "1"]
    q, = (row for row in final if int(row["id"]) == pdg
          and abs(float(row["m"]) - fake_event.MASS) > 1e-9)
    g, = (row for row in final if int(row["id"]) == 21)
    # The snapshot uses the auxiliary shower frame. Both p+ and the beam
    # energy carry the same longitudinal factor, so their ratio is physical.
    return projected_pair(on_shell(vector(q)), on_shell(vector(g)), float(native_root_s))


def first_target_fsr_check(point, pdg, active, born, scale):
    """Validate the inverse and on-shell momentum transfer on an accepted native FSR."""
    from generator.matching.real_counter import fsr_accepted
    from generator.matching.real_kinematics import fsr_parent, inverse_f, lightfront, on_shell, vector

    reserve, = [r for r in active if r["origin"] == "target_fsr"]
    radiator, = [r for r in active if r["origin"] == "hard"]
    real, _ = prepared_H(real_point(point), pdg, -2)
    q, g = (on_shell(vector(row)) for row in real["real"])
    parent = fsr_parent(q, g)
    inverse = inverse_f(q, g, parent, reserve)
    p = vector(radiator)
    residual = float(max(abs(parent - p))) / max(1., abs(float(p[0])))
    if inverse is None or residual > 2e-10 or not fsr_accepted(born, inverse):
        raise ArithmeticError(f"Native target-recoil FSR failed its inverse, residual {residual}")
    scale_error = abs(inverse.t / (scale * scale) - 1.)
    if scale_error > 2e-8:
        raise ArithmeticError(f"Inverse target FSR did not recover the native scale, residual {scale_error}")
    dminus = inverse.mass2 / float(lightfront(parent)[0])
    return dict(parent_residual=residual, scale_residual=scale_error, target_minus_GeV=dminus)


def run_response(draw, request, si, history, out, plan, hard):
    """Evolve the physical response and attach the Born matching terms once."""
    out.mkdir(parents=True, exist_ok=False)
    prepared = request["prepared"]
    kind = request["kind"]
    serial = draw.get("rng_draw_index", draw["global_index"]) * plan["case_slots_per_draw"]
    serial += si * plan["histories"] + history
    rng_index = plan["rng_index_offset"] + serial * plan["rng_index_stride"]
    seed = plan.get("response_seed_base", 81000000) + rng_index * plan.get("response_seed_spacing", 100)
    empty = empty_beam_support(prepared["real"])
    if empty is not None:
        return dict(
            state=request["key"], history=history, rng_index=rng_index, shower=None,
            empty_support=empty, terms=[], matching=None,
            records=[dict(kind="EMPTY_PHYSICAL_SUPPORT", history=history, rep=rep,
                          counts=counts([], plan["measurement"]), physical=None,
                          numerical=None, source=None) for rep in range(plan["fragments"])],
        )
    native = Path(plan["transport_binaries"]["native_if"]["path"]).parent
    radiated = []
    first = ("NONE", 0.)
    pb = isr = fsr = 0
    terms, matching = [], None
    try:
        if kind.startswith("Sg"):
            hard_gluon, ends = fake_event.hard_strings(prepared["real"])
            fake_event.fixed_budget(hard_gluon + ends)
            visible = hard_gluon + ends
        else:
            active, meta = fake_event.begin(prepared["real"], draw["pdg"])
    except fake_event.FixedFakeBudgetError as error:
        # This hard draw still retains its signed weight in the missing-response bound.
        available = hard_gluon + ends if kind == "Sg" else [{"E": root_s(), "px": 0., "py": 0., "pz": 0.}]
        limit = fake_event.short_string_bound(available, plan["measurement"])
        return dict(state=request["key"], history=history, rng_index=rng_index, shower=None,
                    empty_support=str(error), terms=[], matching=None,
                    records=[dict(kind="FIXED_FAKE_BUDGET", history=history, rep=rep, physical=None,
                                  source=None, observable_upper=limit, numerical=None,
                                  counts=counts([], plan["measurement"])) for rep in range(plan["fragments"])])
    if kind == "Sg":
        seed = int(draw["native_seed"]) + 21 + 40 * history
        visible, fsr = fake_event.gluon_fsr(native, visible, out / "gluon_fsr", plan, seed)
    else:
        physical_h = kind == "H"
        if physical_h:
            radiated, pb_info = fake_event.run_pb(
                native, prepared["real"], prepared, active, meta, out / "target", plan, seed)
            pb = pb_info["PB_count"]
        original = prepared["meta"]
        inputs = fake_event.shower_inputs(
            out / "input", active, meta, radiated, original["cap"], original["companion"])
        joint = out / "joint"
        shower_seed = seed + 10 if physical_h or history else shower_seeds(draw["native_seed"])[1]
        summary = fake_event.evolve(native, inputs, joint, plan, shower_seed, "full" if physical_h else "sq")
        first = fake_event.first_step(joint)
        state, ancestor, _ = chain.convert_native(active, joint, inputs[-1])
        visible = fake_event.visible_strings(state, ancestor)
        isr, fsr = int(summary["accepted"]), int(summary["accepted_F"])
        if "born" in request:
            from generator.matching.real_counter import local_region

            first_point = (accepted_pair(joint, draw["pdg"], summary["native_rootS"])
                           if first[0] != "NONE" else None)
            provider = rate_provider(str(Path(plan["rate_parent"]) / "first_rates.so"),
                                     plan["environment"]["LHAPDF_DATA_PATH"])
            terms, matching = matching_terms(provider, draw, hard, request["born"], active,
                                             summary, inputs[-1], first)
            check = (first_target_fsr_check(first_point, draw["pdg"], active, request["born"], first[1])
                     if first[0] == "F" else None)
            matching.update(first_point=first_point,
                            local_MC_counter=first_point is not None and local_region(real_point(first_point)),
                            target_FSR_inverse=check)
            save(out / "MATCHING.json", matching)
    if kind == "H":
        visible, budget = fake_event.primordial(native, visible, radiated, out, plan, seed)
    else:
        budget = fake_event.budget_rows(visible)
    fragmented = fake_event.fragment(native, visible, budget, out, plan, seed, history)
    return dict(state=request["key"], history=history, rng_index=rng_index, records=fragmented,
                matching=matching, terms=terms,
                shower=dict(native_I=isr, native_F=fsr, PB=pb, PB_FSR=0, first=first,
                            no_continuation=kind.startswith("Sq") and not (isr or fsr)))


