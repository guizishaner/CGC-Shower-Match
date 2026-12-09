"""Configuration validation and explicitly selected runtime settings."""

import json
import math
import os
from pathlib import Path

from generator.analysis.observables import valid_angular_bins
from generator.hard.models import validate_coupling, width_parameters
from generator.programs import MODEL, check_target_evolution

COUNTERTERM_RESPONSE_BANK_SIZE = 10_000


def counterterm_response_index(setup, replicate, response):
    """Address each response inside the reserved seed banks."""
    banks = setup.get("response_seed_banks", setup["replicates"])
    batch, bank = divmod(replicate, banks)
    return (bank + 2) * COUNTERTERM_RESPONSE_BANK_SIZE + batch * setup["responses"] + response


def response_seed_layout(shower):
    """Address the four active soft-endpoint streams without overlapping seeds."""
    base = shower.get("response_seed_base")
    if base is None:
        return 81000000, 100
    if (type(base) is not int or base < 81000000 or shower["histories"] != 1
            or shower["fragments"] != 1 or not shower.get("continuous_material_rng", False)):
        raise ValueError("Compact response seeds require one continuous soft-endpoint history and fragment")
    # The offsets 10, 30, 50 and 60 have distinct residues modulo 16.
    return base, 16


def _seed_streams_intersect(first, second, modulus=900000000):
    """Whether two finite arithmetic seed streams intersect after PYTHIA wrapping."""
    a0, a, na, _ = first
    b0, b, nb, _ = second
    if not na or not nb:
        return False
    gcd = math.gcd(a, b)
    stride_n, stride_m = b // gcd, a // gcd
    inverse = pow(a // gcd, -1, b // gcd)
    difference = b0 - a0
    lower, upper = -b * (nb - 1), a * (na - 1)
    ceildiv = lambda x, y: -(-x // y)
    for wrap in range(ceildiv(lower - difference, modulus), (upper - difference) // modulus + 1):
        delta = difference + wrap * modulus
        if delta % gcd:
            continue
        n0 = (delta // gcd * inverse) % stride_n
        m0 = (a * n0 - delta) // b
        lo = max(ceildiv(-n0, stride_n), ceildiv(-m0, stride_m))
        hi = min((na - 1 - n0) // stride_n, (nb - 1 - m0) // stride_m)
        if lo <= hi:
            return True
    return False


def _validate_response_streams(config):
    """Certify the current integer address layout without changing any seed.

    H strip slots and the outside sampler keep their historical addresses.
    Whole reserved ranges are checked, including unused slots, so increasing
    statistics cannot quietly alias an existing PYTHIA random stream.
    """
    s, sh = config["sampling"], config["shower"]
    total, born = s["total_events"], s["s_events"]
    histories, fragments = sh["histories"], sh["fragments"]
    native_stride = s.get("native_seed_stride", 1000)
    base, spacing = response_seed_layout(sh)
    stride = sh.get("rng_index_stride", 64) * spacing
    period = 6 * histories * stride
    origin = base + sh["rng_index_offset"] * spacing
    extended = s.get("h_pt_GeV", s.get("hard_pt_GeV")) != s.get("hard_pt_GeV")
    end = total + (total - born if extended else 0)
    main, outside, gluon = [], [], []

    def add(bank, first, count, state, history, offsets, label, shift=0):
        for offset in offsets:
            start = origin + shift + first * period + (state * histories + history) * stride + offset
            bank.append((start, period, count, label))

    for history in range(histories):
        lund = list(range(60, 60 + fragments))
        add(main, 0, born, 0, history, lund + ([10] if history else []), "Born response")
        for state in (0, 1):
            add(main, born, end - born, state, history, [10, 30, 50, *lund], "H response")
        add(main, born, end - born, 2, history, lund + ([10] if history else []), "H quark projection")
        for offset in (21, *range(81, 81 + fragments)):
            gluon.append((s["native_seed"] + 40 * history + offset, native_stride, born, "Sg FSR/Lund"))

    for i, stream in enumerate(gluon):
        if any(_seed_streams_intersect(stream, other) for other in gluon[:i]):
            raise ValueError("Sg history/fragment seeds overlap in native_seed_stride; reduce histories/fragments or enlarge the stride")

    setup = s.get("counterterm")
    if not setup:
        return
    # Each inverse flavour owns exactly 4096 slots; the repeat stride is 32768.
    if setup["sobol_power"] > 12:
        raise ValueError("counterterm.sobol_power must be <=12 for the 4096-slot inverse seed layout")
    banks = setup.get("response_seed_banks", setup["replicates"])
    if type(banks) is not int or banks < 1:
        raise ValueError("counterterm.response_seed_banks must be a positive integer")
    batches = (setup["replicates"] + banks - 1) // banks
    if batches * setup["responses"] > COUNTERTERM_RESPONSE_BANK_SIZE:
        raise ValueError("Counterterm responses exceed the reserved seed bank")
    reserved = min(banks, setup["replicates"]) * COUNTERTERM_RESPONSE_BANK_SIZE
    for history in range(histories):
        for state in (0, 1):
            add(outside, 2 * COUNTERTERM_RESPONSE_BANK_SIZE, reserved, state, history,
                [10, 30, 50, *range(60, 60 + fragments)], "outside response", 8_000_000 * spacing)
    # The PB executable reads an unsigned 32-bit seed before its own RNG init.
    if any(stream[0] + stream[1] * (stream[2] - 1) >= 2**32 for stream in outside):
        raise ValueError("Outside response seeds exceed the native unsigned seed range")
    native = list(gluon)
    if sh.get("continuous_material_rng", False):
        native.append((s["native_seed"] + total * native_stride, 1, total, "Born first-shower bank"))
        if extended:
            native.append((s["h_strip_native_seed"] + total * native_stride, 1,
                           total - born, "H strip first-shower bank"))
    else:
        native.append((s["native_seed"] + 20000000, native_stride, total, "Born first-shower bank"))
    for i, stream in enumerate(outside):
        if stream[2] > 900000000 // math.gcd(stream[1], 900000000):
            raise ValueError("Outside response seeds repeat after native modulo wrapping")
        for other in (*main, *native, *outside[:i]):
            if _seed_streams_intersect(stream, other):
                raise ValueError("Outside response seeds overlap " + other[3] + "; reduce counterterm replicates or choose a disjoint response seed layout")


def _expand(v):
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return os.path.expandvars(v) if isinstance(v, str) else v


def positive(value):
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _check_physics(c, for_analysis):
    """Check the collision, hard scales, PDF, coupling, target dipole and precision."""
    xp_max = c["run"].get("s_coefficient_xp_max")
    if xp_max is not None and not (positive(xp_max) and xp_max < 1):
        raise ValueError("run.s_coefficient_xp_max must be in (0, 1)")
    if c["collision"]["system"] != "pp" or not positive(c["collision"]["sqrt_s_GeV"]):
        raise ValueError("Positive pp collision energy required")
    if c["collision"]["sqrt_s_GeV"] <= 16:
        raise ValueError("The configured protected proposal requires sqrt(s)>16 GeV")
    if any(not positive(c["hard"][k]) for k in ["mu_min_GeV", "Lambda_GeV", "mu0_GeV"]):
        raise ValueError("Positive hard scales required")
    if c["hard"].get("colour_factors") != "SU3_standard":
        raise ValueError("Use hard.colour_factors=SU3_standard")
    if c["hard"].get("colour_prescription") != "LC_subtraction_then_exact_CF":
        raise ValueError("Use hard.colour_prescription=LC_subtraction_then_exact_CF")
    scales = c["scales"]
    if any(not positive(scales[k]) for k in ["Q_stop_I_GeV", "Q_stop_F_GeV"]):
        raise ValueError("Positive shower stopping scales required")
    if (
        scales["Q_start_S"] not in ["pBT", "sqrt_xp_xA_s"]
        or scales["Q_start_H"] not in ["Mqg", "sqrt_xp_xA_s"]
        or scales["PB_start"] != "inherit_cap"
    ):
        raise ValueError("Unsupported starting-scale prescription")
    inputs = c["inputs"]
    if (
        not inputs["pdf_set"]
        or any(not (v.isalnum() or v in "_+.-") for v in inputs["pdf_set"])
        or type(inputs["pdf_member"]) is not int
        or inputs["pdf_member"] < 0
        or inputs["hard_force_positive"] != 0
    ):
        raise ValueError("Explicit signed PDF set/member required")
    if inputs["native_extrapolation"] is not True:
        raise ValueError("Native PDF extrapolation is required")
    if for_analysis and "alpha_max" not in inputs["alpha_s"]:
        # Archived event analysis reads the recorded weights, not the coupling.
        validate_coupling(dict(inputs["alpha_s"], alpha_max=0.7))
    else:
        validate_coupling(inputs["alpha_s"])
    gbw = c["target"]["gbw"] = width_parameters(c["target"]["gbw"])
    if (
        c["target"]["model"] != "MGBW"
        or not positive(c["target"]["S_perp_mb"])
        or any(not positive(gbw.get(k)) for k in ["Q0_sq_GeV2", "fit_x0", "x_start"])
        or not math.isfinite(gbw["lambda"])
        or gbw["lambda"] < 0
        or gbw["x_start"] >= 1
    ):
        raise ValueError("Select a supported hard dipole and positive saturation-scale parameters with 0<X0<1")
    n = c["numerics"]
    if (
        n["working_digits"] != 110
        or n["decimal_digits"] != 90
        or not 0 < n["event_relative"] <= 0.0002
        or n["tensor_orders"] != [16, 32, 64, 128]
    ):
        raise ValueError("Preserve the validated minimum precision and quadrature coverage")


def _check_sampling(c, require_environment, for_analysis):
    """Check the hard sampler, its pT window, counterterm settings and event counts."""
    gbw = c["target"]["gbw"]
    s = c["sampling"]
    f = s["flavors"]
    if f != [2, 1, 3, -2, -1, -3]:
        raise ValueError("Unknown hard flavour strata")
    method = s["method"]
    if method != "hard_pt_window" and not (for_analysis and method == "protected_D_and_Born_full_support"):
        raise ValueError("New runs require sampling.method=hard_pt_window")
    if method == "hard_pt_window":
        limits = s.get("hard_pt_GeV", [])
        if (len(limits) != 2 or not all(positive(v) for v in limits)
                or limits[0] >= limits[1]
                or 2 * limits[0] >= c["collision"]["sqrt_s_GeV"] * math.sqrt(gbw["x_start"])):
            raise ValueError("The requested hard pT window has no two-parton support")
        selected = s.get("h_pt_GeV", limits)
        if (len(selected) != 2 or not positive(selected[0]) or selected[0] > limits[0]
                or selected[1] != limits[1]):
            raise ValueError("The H window may extend the lower hard momentum bound")
        if require_environment and selected[0] < limits[0]:
            if s["s_events"] < 54:
                raise ValueError("The extended single-gluon region requires at least two draws per low stratum")
        counter = s.get("counterterm")
        if require_environment and (not counter or any(
                type(counter.get(k)) is not int for k in ("replicates", "responses", "sobol_power", "seed", "resample_seed"))
                or not 2 <= counter["replicates"] <= 240 or not 0 < counter["responses"] < COUNTERTERM_RESPONSE_BANK_SIZE
                or not 0 < counter["sobol_power"] <= 18
                or min(counter["seed"], counter["resample_seed"]) < 0):
            raise ValueError("Declare the direct counterterm replicate, sampling and seed settings")
    for k in ["total_events", "s_events", "seed", "phase_seed", "native_seed"]:
        if type(s[k]) is not int or s[k] < 0:
            raise ValueError("Nonnegative integer sampling input required")
    if not 12 <= s["s_events"] <= s["total_events"] - 12:
        raise ValueError("At least two independent B and H draws per flavour required")


def _check_shower(c, require_environment, for_analysis):
    """Check the shower settings and that the hard-draw and response seed blocks are disjoint."""
    s = c["sampling"]
    sh = c["shower"]
    if not for_analysis:
        if sh.get("pb_density") != "fqg" or sh.get("pb_final_state") != "recoil_only":
            raise ValueError("Event production requires the direct Fqg density and recoil-only PB")
        check_target_evolution(c)
    if (not math.isfinite(sh["primordial_sigma_component_GeV"])
            or sh["primordial_sigma_component_GeV"] < 0 or sh["target_primordial"] is not False):
        raise ValueError("Use a nonnegative projectile primordial width and no target primordial kick")
    for k in ("histories", "fragments"):
        if type(sh[k]) is not int or sh[k] < 1:
            raise ValueError("Positive integer response counts required")
    first_stride = s.get("native_seed_stride", 1000)
    response_stride = sh.get("rng_index_stride", 64)
    continuous_material = sh.get("continuous_material_rng", False)
    if type(continuous_material) is not bool:
        raise ValueError("continuous_material_rng must be a boolean")
    if (
        type(first_stride) is not int
        or first_stride < 128
    ):
        raise ValueError("Hard-draw seed blocks must cover the 128-proposal prefix")
    if continuous_material:
        first_end = s["native_seed"] + (first_stride + 2) * s["total_events"]
        if first_end > 800000000:
            raise ValueError("Hard-draw, ISR and FSR seed blocks exceed the native seed namespace")
        strip_start = s.get("h_strip_native_seed")
        extended = s.get("h_pt_GeV", s.get("hard_pt_GeV")) != s.get("hard_pt_GeV")
        if require_environment and extended and (
            type(strip_start) is not int
            or not first_end <= strip_start <= 800000000 - (first_stride + 2) * s["total_events"]
        ):
            raise ValueError("The extended H strips require a disjoint native seed bank")
    else:
        if require_environment and s.get("h_pt_GeV", s.get("hard_pt_GeV")) != s.get("hard_pt_GeV"):
            raise ValueError("The extended H strips use continuous native seed banks")
        if (s["total_events"] - 1) * first_stride + 128 > 10000000:
            raise ValueError("Hard-draw, ISR and FSR seed blocks must be disjoint")
        if s["native_seed"] + (s["total_events"] - 1) * first_stride + 30000128 >= 800000000:
            raise ValueError("Native seed namespace exhausted; declare a new disjoint campaign namespace")
    minimum_response_stride = 1 if continuous_material else 43
    if type(response_stride) is not int or response_stride < minimum_response_stride:
        raise ValueError("Response seed blocks must cover the selected response streams")
    slot = 6 * sh["histories"]
    extended = s.get("h_pt_GeV", s.get("hard_pt_GeV")) != s.get("hard_pt_GeV")
    response_draws = s["total_events"] + (s["total_events"] - s["s_events"] if extended and not for_analysis else 0)
    last = sh["rng_index_offset"] + (response_draws * slot - 1) * response_stride
    response_base, response_spacing = response_seed_layout(sh)
    response_margin = 60 if response_spacing == 16 else 4200
    if (
        type(sh["rng_index_offset"]) is not int
        or sh["rng_index_offset"] < 0
        or response_base + last * response_spacing + response_margin >= min(650000000, s["native_seed"])
        or 800000000 + last * 4 + 1 >= 890000000
    ):
        raise ValueError("Response RNG namespace exhausted")


def _check_hadronization(c, require_environment, for_analysis):
    """Check the Lund fragmentation settings and the fragmentation seed streams."""
    sh = c["shower"]
    h = c["hadronization"]
    if (
        h["provider"] != "native_PYTHIA8_Lund"
        or h["global_colour_reconnection"] is not False
    ):
        raise ValueError("Use standalone Lund with colour reconnection disabled")
    if not for_analysis and h["colour_endpoints"] != "soft_fake_endpoints":
        raise ValueError("Use the soft fake endpoint preset")
    if not for_analysis and sh["fragments"] > 40:
        raise ValueError("Lund replicas must fit in the response seed block")
    if require_environment and not for_analysis:
        _validate_response_streams(c)
    if h["tune"] != "Pythia8.318_frozen":
        raise ValueError("Unsupported fragmentation tune")


def _check_measurement(c):
    """Check the measured species, windows and bins."""
    m = c["measurement"]
    if m["species"] != "charged_final" or not valid_angular_bins(m["delta_phi_edges_degrees"]):
        raise ValueError("Current measurement is charged final hadrons in 15 degree bins")
    for name in ["eta", "trigger_pt", "associate_pt", "eta_spectrum_pt_GeV"]:
        v = m[name]
        if len(v) != 2 or not all(math.isfinite(x) for x in v) or v[0] >= v[1]:
            raise ValueError("Invalid measured window " + name)
    for name in ["single_pt_edges_GeV", "eta_edges"]:
        v = m[name]
        if (
            len(v) < 2
            or not all(math.isfinite(x) for x in v)
            or any(a >= b for a, b in zip(v, v[1:]))
        ):
            raise ValueError("Invalid bins " + name)


def _check_server_and_run(c, require_environment):
    """Check the server resources, resolved paths and run name."""
    for k in [
        "cpus_per_task",
        "build_jobs",
        "draws_per_task",
        "max_concurrent",
        "array_chunk_size",
    ]:
        if type(c["server"][k]) is not int or c["server"][k] < 1:
            raise ValueError("Positive server resources required")
    if require_environment:
        for sec, k in [
            ("run", "output_root"),
            ("inputs", "pdf_data_path"),
            ("server", "pythia8_root"),
            ("server", "lhapdf_root"),
        ]:
            v = c[sec][k]
            if "$" in v or not Path(v).is_absolute():
                raise ValueError("Resolve server path " + sec + "." + k)
    name = c["run"]["name"]
    if (
        not name
        or any(
            x not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-"
            for x in name
        )
        or name in [".", ".."]
    ):
        raise ValueError("Portable simple run name required")


def _check_proposal(c):
    """Check the Born proposal parameters."""
    s = c["sampling"]
    born = s["born"]
    if not positive(born["rapidity_width"]) or not 0 < born["rapidity_uniform_fraction"] < 1:
        raise ValueError("A protected Born rapidity proposal is required")


def _check_native(c, for_analysis):
    """Check the native limits and masses and the PYTHIA ISR screening settings."""
    if any(
        type(c["native"][k]) is not int
        for k in [
            "isr_trial_limit",
            "pb_trial_limit",
            "pb_branch_limit",
            "pb_cell_limit",
            "primordial_attempt_limit",
        ]
    ):
        raise ValueError("Native iteration limits must be integers")
    if any(not positive(v) for v in c["native"].values()):
        raise ValueError("Positive native limits/masses required")
    if not 0 < c["native"]["pb_z_max"] < 1:
        raise ValueError("Invalid z bounds")
    if any(
        not isinstance(line, str) or "=" not in line or "\n" in line
        for group in c["pythia"].values()
        for line in group
    ):
        raise ValueError("Invalid PYTHIA setting line")
    keys = [line.split("=", 1)[0].strip() for line in c["pythia"]["shower_settings"]]
    allowed = {
        "SpaceShower:pT0Ref",
        "SpaceShower:ecmRef",
        "SpaceShower:ecmPow",
        "SpaceShower:pT0parametrization",
    }
    if len(keys) != len(set(keys)) or set(keys) != allowed:
        raise ValueError("Explicit native ISR screening settings required")
    screen = {
        line.split("=", 1)[0].strip(): float(line.split("=", 1)[1])
        for line in c["pythia"]["shower_settings"]
    }
    if (
        any(not math.isfinite(v) for v in screen.values())
        or (not for_analysis and screen["SpaceShower:pT0Ref"] != 0)
        or screen["SpaceShower:ecmRef"] <= 0
        or screen["SpaceShower:pT0parametrization"] not in [0, 1]
    ):
        raise ValueError("Invalid native ISR screening parameters")


def validate(c, require_environment=False, *, for_analysis=False):
    if c.get("schema_version") != 4 or c.get("model") != MODEL:
        raise ValueError("Use the current model and schema_version=4")
    _check_physics(c, for_analysis)
    _check_sampling(c, require_environment, for_analysis)
    _check_shower(c, require_environment, for_analysis)
    _check_hadronization(c, require_environment, for_analysis)
    _check_measurement(c)
    _check_server_and_run(c, require_environment)
    _check_proposal(c)
    _check_native(c, for_analysis)
    return c


def load(path, require_environment=False):
    return validate(
        _expand(json.loads(Path(path).read_text(encoding="utf-8"))), require_environment
    )


def workflow_settings(path):
    """Return the hard-grid path, table reference scale and target profiles."""
    path = Path(path).resolve()
    config = load(path)
    run = config["run"]
    profiles = run.get("Q0_sq_GeV2_profiles", [config["target"]["gbw"]["Q0_sq_GeV2"]])
    if (not isinstance(profiles, list) or not profiles
            or any(type(q) not in (int, float) or not math.isfinite(q) or q <= 0 for q in profiles)):
        raise ValueError("run.Q0_sq_GeV2_profiles must contain positive finite values")
    widths = [str(float(q)).removesuffix(".0") for q in profiles]
    if len(set(widths)) != len(widths):
        raise ValueError("run.Q0_sq_GeV2_profiles must contain distinct values")
    reference = run.get("table_reference_mu0_GeV", 0.2)
    if type(reference) not in (int, float) or not math.isfinite(reference) or reference <= 0:
        raise ValueError("run.table_reference_mu0_GeV must be positive and finite")
    default_grid = "mgbw_hard_grid.json"
    grid = Path(run.get("hard_grid", default_grid))
    if not grid.is_absolute():
        grid = path.parent / grid
        if not grid.is_file() and run.get("hard_grid", default_grid) == default_grid:
            grid = Path(__file__).resolve().parents[1] / "configs" / default_grid
    return str(grid.resolve()), str(reference), *widths


_configuration = None


def configure(configuration):
    global _configuration
    _configuration = configuration


def settings():
    if _configuration is None:

        configure(load(os.environ["GBW_CONFIG"]))
    return _configuration


def root_s():
    return float(settings()["collision"]["sqrt_s_GeV"])


def root_s_decimal():
    from decimal import Decimal

    return Decimal(str(settings()["collision"]["sqrt_s_GeV"]))
