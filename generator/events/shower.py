"""Run shower requests and collect their hadron records."""

import json
from functools import lru_cache
from pathlib import Path

from generator.analysis.observables import counts
from generator.config import root_s
from generator.events.matching import Native, counters, fsr_accepted, matching_terms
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
)
from generator.events.phase_space import (
    fsr_parent,
    inverse_f,
    lightfront,
    local_region,
    on_shell,
    projected_pair,
    vector,
)
from generator.events.sampling import shower_seeds
from generator.files import table


@lru_cache(maxsize=2)
def native_rates(library, pdf_data):
    return Native(library, pdf_data)


def rate_provider(plan):
    """Return the first_rates.so integrator of the build in `plan`, loaded once per process."""
    return native_rates(str(Path(plan["rate_parent"]) / "first_rates.so"),
                        plan["environment"]["LHAPDF_DATA_PATH"])


def native_folder(plan):
    """Return the folder holding the C++ programs of the build in `plan`."""
    return Path(plan["transport_binaries"]["native_if"]["path"]).parent


def local_counters(draw, evaluated, pdf, plan, out, tables):
    """Run the native ISR and FSR inverse counters of a real-emission draw in the local region."""
    if evaluated[1] is None or draw["category"] == "B":
        return None
    r = real_point(draw["point"])
    if not local_region(r):
        return None
    prepared = prepared_H(r, draw["pdg"], -2)
    q, g = (on_shell(vector(row)) for row in prepared["real"])
    native = native_folder(plan)
    provider = rate_provider(plan)
    inverse = out / "inverse"
    inverse.mkdir()
    return counters(q, g, draw["pdg"], tables, pdf, provider, native, plan,
                    inverse, draw["native_seed"])


def accepted_pair(folder, pdg, native_root_s):
    """Read the real partons at the first accepted branch of the Born shower."""
    final = [row for row in table(folder / "accepted_1.tsv") if row["final"] == "1"]
    q, = (row for row in final if int(row["id"]) == pdg
          and abs(float(row["m"]) - MASS) > 1e-9)
    g, = (row for row in final if int(row["id"]) == 21)
    # The snapshot uses the auxiliary shower frame. Both p+ and the beam
    # energy carry the same longitudinal factor, so their ratio is physical.
    return projected_pair(on_shell(vector(q)), on_shell(vector(g)), float(native_root_s))


def first_target_fsr_check(point, pdg, active, born, scale):
    """Validate the inverse and on-shell momentum transfer on an accepted native FSR."""
    reserve, = [r for r in active if r["origin"] == "target_fsr"]
    radiator, = [r for r in active if r["origin"] == "hard"]
    real = prepared_H(real_point(point), pdg, -2)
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


def response_seed(draw, plan, state_index, history):
    """Return the RNG index and native seed of one history of one request."""
    serial = draw.get("rng_draw_index", draw["global_index"]) * plan["case_slots_per_draw"]
    serial += state_index * plan["histories"] + history
    rng_index = plan["rng_index_offset"] + serial * plan["rng_index_stride"]
    seed = plan.get("response_seed_base", 81000000) + rng_index * plan.get("response_seed_spacing", 100)
    return rng_index, seed


def run_response(draw, request, state_index, history, out, plan, hard):
    """Run one request and history through the native programs and fragmentation.

    Sg uses gluon FSR. H uses PB recoil, the joint ISR/FSR shower, and a
    primordial kick. Quark requests use the joint shower; only the Born quark
    request carries the first-emission matching terms. All use Lund fragmentation.
    """
    out.mkdir(parents=True, exist_ok=False)
    prepared = request["prepared"]
    kind = request["kind"]
    rng_index, seed = response_seed(draw, plan, state_index, history)
    empty = empty_beam_support(prepared["real"])
    if empty is not None:
        return dict(
            state=request["key"], history=history, rng_index=rng_index, shower=None,
            empty_support=empty, terms=[], matching=None,
            records=[dict(kind="EMPTY_PHYSICAL_SUPPORT", history=history, rep=rep,
                          counts=counts([], plan["measurement"]), physical=None,
                          numerical=None, source=None) for rep in range(plan["fragments"])],
        )
    native = native_folder(plan)
    radiated = []
    first_emission = ("NONE", 0.)
    pb_count = isr_count = fsr_count = 0
    terms, matching = [], None

    # Close the colour strings and reserve the beam momentum before showering.
    try:
        if kind.startswith("Sg"):
            hard_gluon, ends = hard_strings(prepared["real"])
            fixed_budget(hard_gluon + ends)
            visible = hard_gluon + ends
        else:
            active, meta = begin(prepared["real"], draw["pdg"])
    except FixedFakeBudgetError as error:
        # This hard draw still retains its signed weight in the missing-response bound.
        if kind == "Sg":
            available = hard_gluon + ends
        else:
            available = [{"E": root_s(), "px": 0., "py": 0., "pz": 0.}]
        limit = short_string_bound(available, plan["measurement"])
        return dict(state=request["key"], history=history, rng_index=rng_index, shower=None,
                    empty_support=str(error), terms=[], matching=None,
                    records=[dict(kind="FIXED_FAKE_BUDGET", history=history, rep=rep, physical=None,
                                  source=None, observable_upper=limit, numerical=None,
                                  counts=counts([], plan["measurement"])) for rep in range(plan["fragments"])])
    if kind == "Sg":
        seed = int(draw["native_seed"]) + 21 + 40 * history
        visible, fsr_count = gluon_fsr(native, visible, out / "gluon_fsr", plan, seed)
    else:
        # Only real pairs receive target PB recoil before the joint shower.
        if kind == "H":
            radiated, pb_info = run_pb(
                native, prepared, active, meta, out / "target", plan, seed,
            )
            pb_count = pb_info["PB_count"]
        original = prepared["meta"]
        inputs = shower_inputs(
            out / "input", active, meta, radiated, original["cap"], original["companion"],
        )
        shower_state = inputs[3]
        joint = out / "joint"
        if kind == "H" or history:
            shower_seed = seed + 10
        else:
            shower_seed = shower_seeds(draw["native_seed"])[1]
        mode = "full" if kind == "H" else "sq"
        summary = evolve(native, inputs, joint, plan, shower_seed, mode)
        first_emission = first_step(joint)
        partons, metadata, _ = convert_native(active, joint, shower_state)
        visible = visible_strings(partons, metadata)
        isr_count = int(summary["accepted"])
        fsr_count = int(summary["accepted_F"])

        # Born matching depends on the first accepted emission of this history.
        if "born" in request:
            family, scale = first_emission
            first_point = None
            if family != "NONE":
                first_point = accepted_pair(joint, draw["pdg"], summary["native_rootS"])
            provider = rate_provider(plan)
            terms, matching = matching_terms(
                provider, draw, hard, request["born"], active, summary, shower_state, first_emission,
            )
            check = None
            if family == "F":
                check = first_target_fsr_check(
                    first_point, draw["pdg"], active, request["born"], scale,
                )
            matching.update(
                first_point=first_point,
                local_MC_counter=first_point is not None and local_region(real_point(first_point)),
                target_FSR_inverse=check,
            )
            (out / "MATCHING.json").write_text(json.dumps(matching, indent=2, allow_nan=False) + "\n")

    # Only H receives a primordial kick; every request is then fragmented.
    if kind == "H":
        visible, budget = primordial(native, visible, radiated, out, plan, seed)
    else:
        budget = budget_rows(visible)
    fragmented = fragment(native, visible, budget, out, plan, seed, history)
    return dict(
        state=request["key"], history=history, rng_index=rng_index, records=fragmented,
        matching=matching, terms=terms,
        shower=dict(
            native_I=isr_count, native_F=fsr_count, PB=pb_count, PB_FSR=0,
            first=first_emission,
            no_continuation=kind.startswith("Sq") and not (isr_count or fsr_count),
        ),
    )
