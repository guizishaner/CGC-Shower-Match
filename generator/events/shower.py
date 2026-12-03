"""Run shower requests and collect their hadron records."""

from functools import lru_cache
from pathlib import Path

from generator.analysis.observables import counts
from generator.config import root_s
from generator.events.matching import Native, matching_terms
from generator.events.partons import (
    FixedFakeBudgetError,
    MASS,
    begin,
    budget_rows,
    empty_beam_support,
    fixed_budget,
    hard_strings,
    prepared_H,
    real_point,
    save as request_save,
    short_string_bound,
    visible_strings,
)
from generator.events.programs import (
    convert_native,
    evolve,
    first_step,
    fragment,
    gluon_fsr,
    primordial,
    run_pb,
    shower_inputs,
    tab,
)
from generator.events.sampling import shower_seeds

@lru_cache(maxsize=2)
def rate_provider(library, pdf_data):
    return Native(library, pdf_data)


def local_counters(draw, evaluated, pdf, plan, out, tables):
    """Run the native ISR and FSR inverse counters of a real-emission draw in the local region."""
    from generator.events.matching import counters
    from generator.events.phase_space import local_region
    from generator.events.phase_space import on_shell
    from generator.events.phase_space import vector as real_kinematics_vector

    if evaluated[1] is None or draw["category"] == "B":
        return None
    r = real_point(draw["point"])
    if not local_region(r):
        return None
    prepared, _ = prepared_H(r, draw["pdg"], -2)
    q, g = (on_shell(real_kinematics_vector(row)) for row in prepared["real"])
    native = Path(plan["transport_binaries"]["native_if"]["path"]).parent
    provider = rate_provider(str(Path(plan["rate_parent"]) / "first_rates.so"),
                             plan["environment"]["LHAPDF_DATA_PATH"])
    inverse = out / "inverse"
    inverse.mkdir()
    return counters(q, g, draw["pdg"], tables, pdf, provider, native, plan,
                    inverse, draw["native_seed"])


def accepted_pair(folder, pdg, native_root_s):
    """Read the real partons at the first accepted branch of the Born shower."""
    from generator.events.phase_space import on_shell
    from generator.events.phase_space import projected_pair
    from generator.events.phase_space import vector as real_kinematics_vector

    final = [row for row in tab(folder / "accepted_1.tsv") if row["final"] == "1"]
    q, = (row for row in final if int(row["id"]) == pdg
          and abs(float(row["m"]) - MASS) > 1e-9)
    g, = (row for row in final if int(row["id"]) == 21)
    # The snapshot uses the auxiliary shower frame. Both p+ and the beam
    # energy carry the same longitudinal factor, so their ratio is physical.
    return projected_pair(on_shell(real_kinematics_vector(q)), on_shell(real_kinematics_vector(g)), float(native_root_s))


def first_target_fsr_check(point, pdg, active, born, scale):
    """Validate the inverse and on-shell momentum transfer on an accepted native FSR."""
    from generator.events.matching import fsr_accepted
    from generator.events.phase_space import fsr_parent
    from generator.events.phase_space import inverse_f
    from generator.events.phase_space import lightfront
    from generator.events.phase_space import on_shell
    from generator.events.phase_space import vector as real_kinematics_vector

    reserve, = [r for r in active if r["origin"] == "target_fsr"]
    radiator, = [r for r in active if r["origin"] == "hard"]
    real, _ = prepared_H(real_point(point), pdg, -2)
    q, g = (on_shell(real_kinematics_vector(row)) for row in real["real"])
    parent = fsr_parent(q, g)
    inverse = inverse_f(q, g, parent, reserve)
    p = real_kinematics_vector(radiator)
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
            hard_gluon, ends = hard_strings(prepared["real"])
            fixed_budget(hard_gluon + ends)
            visible = hard_gluon + ends
        else:
            active, meta = begin(prepared["real"], draw["pdg"])
    except FixedFakeBudgetError as error:
        # This hard draw still retains its signed weight in the missing-response bound.
        available = hard_gluon + ends if kind == "Sg" else [{"E": root_s(), "px": 0., "py": 0., "pz": 0.}]
        limit = short_string_bound(available, plan["measurement"])
        return dict(state=request["key"], history=history, rng_index=rng_index, shower=None,
                    empty_support=str(error), terms=[], matching=None,
                    records=[dict(kind="FIXED_FAKE_BUDGET", history=history, rep=rep, physical=None,
                                  source=None, observable_upper=limit, numerical=None,
                                  counts=counts([], plan["measurement"])) for rep in range(plan["fragments"])])
    if kind == "Sg":
        seed = int(draw["native_seed"]) + 21 + 40 * history
        visible, fsr = gluon_fsr(native, visible, out / "gluon_fsr", plan, seed)
    else:
        physical_h = kind == "H"
        if physical_h:
            radiated, pb_info = run_pb(
                native, prepared["real"], prepared, active, meta, out / "target", plan, seed)
            pb = pb_info["PB_count"]
        original = prepared["meta"]
        inputs = shower_inputs(
            out / "input", active, meta, radiated, original["cap"], original["companion"])
        joint = out / "joint"
        shower_seed = seed + 10 if physical_h or history else shower_seeds(draw["native_seed"])[1]
        summary = evolve(native, inputs, joint, plan, shower_seed, "full" if physical_h else "sq")
        first = first_step(joint)
        state, ancestor, _ = convert_native(active, joint, inputs[-1])
        visible = visible_strings(state, ancestor)
        isr, fsr = int(summary["accepted"]), int(summary["accepted_F"])
        if "born" in request:
            from generator.events.phase_space import local_region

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
            request_save(out / "MATCHING.json", matching)
    if kind == "H":
        visible, budget = primordial(native, visible, radiated, out, plan, seed)
    else:
        budget = budget_rows(visible)
    fragmented = fragment(native, visible, budget, out, plan, seed, history)
    return dict(state=request["key"], history=history, rng_index=rng_index, records=fragmented,
                matching=matching, terms=terms,
                shower=dict(native_I=isr, native_F=fsr, PB=pb, PB_FSR=0, first=first,
                            no_continuation=kind.startswith("Sq") and not (isr or fsr)))
