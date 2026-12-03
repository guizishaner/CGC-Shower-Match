"""Prepare runs, process draws and evaluate outside counterterms."""

import json
import math
import mpmath as mp
import numpy as np
import os
import shutil
import time
import traceback
from collections import Counter
from decimal import Decimal, localcontext
from pathlib import Path
from scipy.special import expit, logit, ndtr, ndtri
from scipy.stats import qmc
from tempfile import TemporaryDirectory

from generator.analysis.statistics import fields, vector as ledger_vector
from generator.config import configure, load as config_load, response_seed_layout, validate
from generator.events.matching import counters
from generator.events.partons import hard_requests, real_point
from generator.events.phase_space import LD
from generator.events.shower import rate_provider, run_response
from generator.files import read as events_read, save as events_save
from generator.programs import environment, execute, fragmentation, parameters
from generator.tables.read import HardTables, bind_inputs, read_bundle

SHOWER_SEQUENCE = "quark_joint_IF_gluon_FSR_H_PB_joint_IF"


MATCHING = "local_real_and_direct_outside"


def open_run(path, *, for_analysis=False):
    path = Path(path).resolve()
    return path, validate(events_read(path / "CONFIG.json"), require_environment=not for_analysis,
                          for_analysis=for_analysis)


def prepare(config_path, output, *, tables, q0_sq=None, lanes=None):
    from hashlib import sha256
    from math import ceil

    from generator.kernels.coordinate import directory as coordinate_directory
    from generator.hard.physical_fraction import PHYSICAL_SCHEME_ID
    from generator.events.sampling import bank

    config = config_load(config_path)
    configure(config)
    if lanes is not None and lanes < 1:
        raise ValueError("The number of event shards must be positive")
    if q0_sq is not None:
        config["target"]["gbw"]["Q0_sq_GeV2"] = q0_sq
    output = Path(output).resolve()
    source = Path(__file__).resolve().parents[2]
    if output.is_relative_to(source) and source / "results" / "runs" not in output.parents:
        raise ValueError("Inside the release, write each run under results/runs/<name>")
    config["run"]["output_root"] = str(output.parent)
    config["run"]["kernel_cache"] = str(coordinate_directory())
    validate(config, require_environment=True)
    if output.exists():
        raise FileExistsError(output)
    directory = Path(tables).resolve()
    metadata = read_bundle(directory, config)
    h_recipe = metadata.get("H_quadrature", {}).get("kernel_recipe_sha256")
    if h_recipe is not None:
        from generator.kernels.four_point import kernel_recipe

        if kernel_recipe() != h_recipe:
            raise ValueError("The run's H coordinate recipe differs from its hard table")
    for name in ("k1_coarse", "k1_fine", "k1_refined", "angular_geometry"):
        path = coordinate_directory() / (name + ".npz")
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Run build-kernels before prepare.")
    draws = bank(config, source / "configs/proposal_D.json")
    if len(draws) != config["sampling"]["total_events"]:
        raise ValueError("Draw bank size disagrees with the configured run")
    if not set(config["sampling"]["flavors"]).issubset(metadata["grid"]["flavors"]):
        raise ValueError("The hard bundle does not contain the requested flavour strata")
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "input_tables"
    bind_inputs(directory, inputs)
    events_save(output / "CONFIG.json", config)
    build = output / "build"
    build.mkdir()
    server = config["server"]
    commands = [
        [
            server["cmake_command"],
            str(source),
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG",
            "-DPYTHIA8_ROOT=" + server["pythia8_root"],
            "-DLHAPDF_ROOT=" + server["lhapdf_root"],
        ],
        [server["cmake_command"], "--build", str(build), "--target", "event_generator",
         "--", "-j" + str(server["build_jobs"])],
    ]
    for index, command in enumerate(commands):
        execute(command, output / f"build_{index}.log", config, cwd=build)
    (output / "native_parameters.tsv").write_text(parameters(config))
    (output / "FRAGMENTATION.cmnd").write_text(fragmentation(config))
    activate(output, config)
    events_save(output / "DRAWS.json", draws)
    env = environment(config)
    native_environment = {name: env[name] for name in ["PYTHIA8DATA", "LHAPDF_DATA_PATH"]}
    binaries = {
        name: {"path": str(build / "bin/core" / name)}
        for name in ["native_if", "pb_recoil", "pb_resume", "pb_boundary", "endstage", "gluon_fsr"]
    }
    seed_base, seed_spacing = response_seed_layout(config["shower"])
    plan = {
        "tables": {"source": str(directory), "directory": str(inputs), "format_version": metadata["format_version"]},
        "rate_parent": str(build / "lib"),
        "parameters": str(output / "native_parameters.tsv"),
        "fragmentation": str(output / "FRAGMENTATION.cmnd"),
        "environment": native_environment,
        "histories": config["shower"]["histories"],
        "fragments": config["shower"]["fragments"],
        "case_slots_per_draw": 6 * config["shower"]["histories"],
        "rng_index_offset": config["shower"]["rng_index_offset"],
        "rng_index_stride": config["shower"].get("rng_index_stride", 64),
        "response_seed_base": seed_base,
        "response_seed_spacing": seed_spacing,
        "transport_binaries": binaries,
        "measurement": config["measurement"],
        "hard_scheme": PHYSICAL_SCHEME_ID,
        "dps_mu0_GeV": config["hard"]["mu0_GeV"],
        "dps_table_mu0_GeV": metadata["hard"]["mu0_GeV"],
        "shower_sequence": SHOWER_SEQUENCE,
        "pb_density": config["shower"]["pb_density"],
        "pb_final_state": config["shower"]["pb_final_state"],
        "model": config["model"],
        "negative_weights_kept": True,
        "finite_S_compensators": True,
        "mc_matching": MATCHING,
    }
    events_save(output / "PLAN.json", plan)
    lanes = min(len(draws), lanes or ceil(len(draws) / server["draws_per_task"]))
    for lane in range(lanes):
        events_save(output / "draw_shards" / f"{lane:04}.json", draws[lane::lanes])
    events_save(output / "PREPARED.json", dict(lanes=lanes,
        common_kinematics_sha256=sha256((output / "DRAWS.json").read_bytes()).hexdigest()))
    return output


def activate(run, config):
    configure(config)
    os.environ["GBW_CONFIG"] = str(run / "CONFIG.json")
    os.environ["GBW_NATIVE_PARAMETERS"] = str(run / "native_parameters.tsv")
    os.environ["GBW_COUPLING_LIBRARY"] = str(run / "build/lib/libgbw_coupling.so")
    os.environ["GBW_KERNEL_CACHE"] = config["run"]["kernel_cache"]
    os.environ.update(environment(config))


def point(run, config, draw, plan, tables, pdf):
    from generator.events.partons import requests as request_requests
    from generator.events.shower import local_counters
    from generator.events.shower import run_response

    output = run / "points" / draw["key"]
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    events_save(output / "DRAW.json", draw)
    mp.mp.dps = config["numerics"]["working_digits"]
    evaluated = tables.evaluate(draw)
    subtraction = local_counters(draw, evaluated, pdf, plan, output, tables)
    states, hard = request_requests(draw, pdf, config, output, tables, evaluated, subtraction)
    events_save(output / "HARD.json", hard)
    events_save(output / "REQUESTS.json", states)
    responses = []
    for state_index, state in enumerate(states):
        for history in range(plan["histories"]):
            folder = output / "responses" / state["key"] / f"{history:02}"
            response = run_response(draw, state, state_index, history, folder, plan, hard)
            responses.append(response)
    events_save(output / "RESPONSES.json", responses)
    events_save(
        output / "RESULT.json",
        {
            "status": "COMPLETE",
            "key": draw["key"],
            "category": draw["category"],
            "support_zero": bool(hard.get("support_zero", False)) or (
                bool(responses) and all(response["shower"] is None for response in responses)
            ),
            "conditional_states": len(states),
            "empty_physical_support_states": sum(
                all(response["shower"] is None for response in responses
                    if response["state"] == state["key"]) for state in states
            ),
            "histories": len(responses),
            "hadron_records": sum(
                record["source"] is not None
                for response in responses
                for record in response["records"]
            ),
            "group_id": draw["independent_covariance_group"],
            "N": draw["N"],
            "wall_seconds": time.monotonic() - started,
        },
    )


def physical_response(point, config, key):
    """Reduce one original draw, with all its signed conditional responses."""
    result = events_read(point / "RESULT.json")
    requests = {r["key"]: r for r in events_read(point / "REQUESTS.json")}
    responses = events_read(point / "RESPONSES.json")
    histories, fragments = (config["shower"][k] for k in ("histories", "fragments"))
    usage = Counter(r["state"] for r in responses)
    if (result["status"], result["key"]) != ("COMPLETE", key) or usage != dict.fromkeys(requests, histories):
        raise ValueError("An original draw has incomplete shower histories")

    size = len(fields(config["measurement"]))
    components = {name: [Decimal(0)] * size for name in ("Sq", "Sg", "H")}
    errors, missing = [Decimal(0)] * size, [Decimal(0)] * size
    closure = shell = 0.
    stats = Counter()
    with localcontext() as context:
        context.prec = 110
        for response in responses:
            request = requests[response["state"]]
            kind = request["kind"]
            sector = kind if kind in ("Sg", "H") else "Sq"
            terms = [*request["terms"], *response.get("terms", [])]
            norm = histories * fragments
            weight = sum(Decimal(t["weight"]) for t in terms) / norm
            radius = sum(Decimal(t["error"]) for t in terms) / norm
            if len(response["records"]) != fragments:
                raise ValueError("A shower history has incomplete fragmentation")
            first = response.get("matching")
            if first is not None:
                stats["born_first_" + first["first"][0]] += 1
            if sector == "Sg" and response["shower"] is not None:
                stats["gluon_shower_branches"] += response["shower"]["native_F"]
            for record in response["records"]:
                stats["conditional_response_records"] += 1
                check = record["physical"]
                obs = ledger_vector(record["counts"])
                if check is not None:
                    stats["physical_hadron_records"] += 1
                    closure = max(closure, float(check["closure"]))
                    shell = max(shell, float(check["shell"]))
                elif record["kind"] in ("LUND_THRESHOLD", "FIXED_FAKE_BUDGET", "EMPTY_PHYSICAL_SUPPORT") and not any(obs):
                    stats[record["kind"]] += 1
                else:
                    raise ValueError("An incomplete response cannot contribute a physical zero")
                bound = record.get("observable_upper", [0] * size)
                if len(obs) != size or len(bound) != size:
                    raise ValueError("Fragmentation counts or bounds do not match the configured observable bins")
                for i, (n, b) in enumerate(zip(obs, bound)):
                    components[sector][i] += weight * int(n)
                    lost = (abs(weight) + radius) * Decimal(str(b))
                    errors[i] += radius * int(n) + lost
                    missing[i] += lost
        signed = [sum(col) for col in zip(*components.values())]
    if stats["physical_hadron_records"] != result["hadron_records"]:
        raise ValueError("Hadron response counts differ from their receipt")
    return dict(values=list(map(float, signed)), errors=list(map(float, errors)),
                components={k: list(map(float, v)) for k, v in components.items()},
                closure=closure, shell=shell, stats=stats, support_zero=result["support_zero"],
                missing_response_radius=list(map(float, missing)))


def completed_rows(path, *, recover=False):
    """Read the journal, discarding a partial final line only during a locked resume."""
    rows = {}
    if not path.exists():
        return rows
    with path.open("r+b" if recover else "rb") as journal:
        while line := journal.readline():
            if not line.endswith(b"\n"):
                if not recover:
                    raise ValueError("An event shard has an interrupted final record")
                journal.seek(-len(line), os.SEEK_CUR)
                journal.truncate()
                break
            row = json.loads(line)
            if row["index"] in rows:
                raise ValueError("Duplicate original draw in the event ledger")
            rows[row["index"]] = row
    return rows


def events(run, lane):
    import fcntl

    run, config = open_run(run)
    plan = events_read(run / "PLAN.json")
    if (plan["mc_matching"], plan["shower_sequence"]) != (MATCHING, SHOWER_SEQUENCE):
        raise ValueError("Prepare a new run with the current matching and shower sequence")
    if not 0 <= lane < events_read(run / "PREPARED.json")["lanes"]:
        raise ValueError("The event shard index is outside the requested bank")
    activate(run, config)
    folder = run / "events"
    folder.mkdir(exist_ok=True)
    with (folder / f"{lane:04}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        process_shard(run, config, plan, lane)


def process_shard(run, config, plan, lane):
    folder = run / "events"
    log = folder / f"{lane:04}.jsonl"
    done = folder / f"{lane:04}.done.json"
    if done.is_file():
        return
    draws = events_read(run / "draw_shards" / f"{lane:04}.json")
    previous = completed_rows(log, recover=True)
    tables = HardTables(run / "input_tables", config)
    failed = []
    with log.open("a", buffering=1, encoding="utf-8") as ledger:
        for draw in draws:
            key, index, pdg = draw["key"], draw["global_index"], draw["pdg"]
            if index in previous:
                if previous[index]["key"] != key:
                    raise ValueError("A resume record belongs to a different draw")
                continue
            pdf = tables.coefficient_evaluator(pdg).pdf
            with TemporaryDirectory(prefix="cgc-mgbw-", dir=os.environ.get("SLURM_TMPDIR")) as temp:
                work = Path(temp)
                try:
                    point(work, config, draw, plan, tables, pdf)
                    row = physical_response(work / "points" / key, config, key)
                except Exception as error:
                    failed.append(key)
                    keep = run / "failures" / f"{lane:04}"
                    keep.mkdir(parents=True, exist_ok=True)
                    attempt = f"{key}-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
                    shutil.make_archive(str(keep / attempt), "gztar", root_dir=work)
                    events_save(keep / (attempt + ".json"), dict(message=str(error), traceback=traceback.format_exc()))
                    continue
            ledger.write(json.dumps(dict(index=index, key=key, **row), allow_nan=False,
                                    separators=(",", ":")) + "\n")
    if failed or len(completed_rows(log)) != len(draws):
        raise RuntimeError(f"Shard {lane} is incomplete. Finished draws and failure records were retained.")
    events_save(done, dict(shard=lane, draws=len(draws)))
    print(f"Event shard {lane}: {len(draws)} completed", flush=True)


REGIONS = ("low_g", "low_q", "high_g", "high_q")


def pair_proposal(cube, region, config):
    """Draw in K_T, pair plus momentum, one daughter p_T, and its plus fraction.

    The selected daughter and its transverse vector define both real partons.
    The density is in dy_q d2p_q dy_g d2p_g, including the global azimuth.
    """
    a, b, c, d, e, f, h = cube.T
    beam = config["collision"]["sqrt_s_GeV"]
    x0 = config["target"]["gbw"]["x_start"]
    born_low, born_high = config["sampling"]["hard_pt_GeV"]
    lo, hi = config["sampling"].get("h_pt_GeV", (born_low, born_high))
    shape = config["sampling"]["born"]
    log_span = math.log(born_high / born_low)
    kt = born_low * np.exp(log_span * a)
    ylow, yhigh = np.log(kt / (beam*x0)), np.log(beam/kt)
    mean, width = shape["rapidity_mean"], shape["rapidity_width"]
    flat = shape["rapidity_uniform_fraction"]
    al, ah = ndtr((ylow-mean)/width), ndtr((yhigh-mean)/width)
    y = np.where(b < flat, ylow + (yhigh-ylow)*b/flat,
                 mean + width*ndtri(al + (ah-al)*(b-flat)/(1-flat)))
    y_pdf = flat/(yhigh-ylow) + (1-flat)*np.exp(-0.5*((y-mean)/width)**2)/(math.sqrt(math.tau)*width*(ah-al))
    pp = kt * np.exp(y)
    phi, psi = math.tau*c, math.tau*d
    m2 = x0 * beam * pp
    m = np.sqrt(m2)
    radius_max = (m2-kt*kt)/(2*(m-kt*np.cos(psi)))
    start = 0.0 if region.startswith("low") else hi
    end = np.minimum(lo, radius_max) if start == 0.0 else radius_max
    valid = end > start
    end = np.where(valid, end, start + 1.)
    if start == 0:
        pt = e * end
        radial_pdf = 1/end
    else:
        # Resolve the populated edge near 30 GeV with a nonzero broad tail.
        length = np.log1p((end-start)/2)
        pt = start + 2*np.expm1(e*length)
        radial_pdf = 1/(length*(pt-start+2))
    kx, ky = kt*np.cos(phi), kt*np.sin(phi)
    px, py = pt*np.cos(phi+psi), pt*np.sin(phi+psi)
    rx, ry = kx-px, ky-py
    other = np.hypot(rx, ry)
    disc = (m2-(pt+other)**2)*(m2-(pt-other)**2)
    valid &= disc > 0
    radius = np.sqrt(np.maximum(0., disc))
    high = (m2+pt**2-other**2+radius)/(2*m2)
    low = pt**2/(m2*np.maximum(high, 1e-100))
    valid &= (low > 0) & (low < high) & (high < 1)
    low, high = np.where(valid, low, .001), np.where(valid, high, .999)
    log_l, log_h = logit(low), logit(high)
    v = np.where(h < .8, expit(log_l + (log_h-log_l)*f), low + (high-low)*f)
    fraction_pdf = .8/((log_h-log_l)*v*(1-v)) + .2/(high-low)
    density = y_pdf*radial_pdf*fraction_pdf*v*(1-v)/(math.tau**2*log_span*kt**2*pt)
    x = pp/beam
    qp, gp = (np.stack((rx, ry), axis=-1), np.stack((px, py), axis=-1))
    xq, xg = (x*(1-v), x*v)
    if region.endswith("_q"):
        qp, gp, xq, xg = gp, qp, xg, xq
    p, q = np.linalg.norm(qp, axis=1), np.linalg.norm(gp, axis=1)
    # Disjoint ownership at the intersections of the excluded strips.
    if region == "low_q":
        valid &= q >= lo
    elif region == "high_g":
        valid &= p >= lo
    elif region == "high_q":
        valid &= (q >= lo) & (q <= hi)
    xh = (p*p/xq + q*q/xg)/(beam*beam)
    return qp, gp, xq, xg, p, q, xh, density, valid


def vector(pt, x, beam):
    pt = np.asarray(pt, dtype=LD)
    plus = LD(x)*beam
    minus = np.dot(pt,pt)/plus
    return np.array([(plus+minus)/2, *pt, (plus-minus)/2], dtype=LD)


def replicate(run, index):
    """Produce one unbiased signed histogram from a scrambled real-phase-space net."""
    _, cfg = open_run(run)
    activate(run, cfg)
    mp.mp.dps = cfg["numerics"]["working_digits"]
    plan = events_read(run / "PLAN.json")
    setup = cfg["sampling"]["counterterm"]
    if not 0 <= index < setup["replicates"]:
        raise ValueError("The outside counterterm index is outside the sample")
    dest = run / "counterterms" / f"{index:04}.json"
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    repeat = index + 2
    power, size = setup["sobol_power"], setup["responses"]
    points = 2**power
    beam = cfg["collision"]["sqrt_s_GeV"]
    native = Path(plan["transport_binaries"]["native_if"]["path"]).parent
    provider = rate_provider(str(Path(plan["rate_parent"]) / "first_rates.so"),
                                       plan["environment"]["LHAPDF_DATA_PATH"])
    tables = HardTables(run / "input_tables", cfg)
    dim = len(fields(plan["measurement"]))
    counts, errors, missing = (np.zeros(dim) for _ in range(3))
    integrals = np.zeros(2)
    candidates, weights, radii = [], [], []
    flavours = cfg["sampling"]["flavors"]
    for ir, region in enumerate(REGIONS):
        for f, pdg in enumerate(flavours):
            pdf = tables.coefficient_evaluator(pdg).pdf
            seed = np.random.SeedSequence([setup["seed"], ir, repeat, f]).generate_state(1)[0]
            cube = qmc.Sobol(7, scramble=True, seed=int(seed)).random_base2(power)
            qt, gt, xq, xg, _, _, _, density, valid = pair_proposal(cube, region, cfg)
            for i in np.flatnonzero(valid):
                q, g = vector(qt[i], xq[i], beam), vector(gt[i], xg[i], beam)
                with TemporaryDirectory(prefix="direct-", dir=os.environ.get("SLURM_TMPDIR")) as tmp:
                    seed = 361000000 + ir*10000000 + repeat*32768 + f*4096 + int(i)
                    terms = counters(q, g, pdg, tables, pdf, provider, native, plan, Path(tmp), seed)
                val = np.array([float(terms[k].value) for k in ("I", "F")]) / density[i]
                integrals += val
                weight = val.sum()
                if not weight:
                    continue
                point = dict(x1=float(xq[i]), x2=float(xg[i]), p1=qt[i].tolist(), p2=gt[i].tolist())
                candidates.append((pdg, point))
                weights.append(weight)
                radii.append(sum(terms[k].error for k in ("I", "F")) / density[i])
    total = math.fsum(map(abs, weights))
    if total:
        rng = np.random.default_rng(np.random.SeedSequence([setup["resample_seed"], repeat]))
        chosen = rng.choice(len(weights), size=size, p=np.abs(weights) / total)
        # The mismatch between candidate and resampled densities cancels in the event weight.
        proxy = dict(plan, rng_index_offset=plan["rng_index_offset"] + 8_000_000)
        for i, j in enumerate(chosen):
            pdg, point = candidates[j]
            pdf = tables.coefficient_evaluator(pdg).pdf
            weight = -math.copysign(total / (points * size), weights[j])
            error = abs(weight) * radii[j] / abs(weights[j])
            draw = dict(pdg=pdg, global_index=repeat*10000+i, key=f"C_{repeat}_{i}")
            states = hard_requests(real_point(point), pdg, pdf, weight, error,
                                           channel="MC_direct_outside")
            with TemporaryDirectory(prefix="counter-hadron-", dir=os.environ.get("SLURM_TMPDIR")) as tmp:
                for k, state in enumerate(states):
                    term = state["terms"][0]
                    w, e = float(term["weight"]), float(term["error"])
                    for history in range(plan["histories"]):
                        path = Path(tmp) / f"{k}-{history}"
                        response = run_response(draw, state, k, history, path, proxy, {})
                        norm = plan["histories"] * plan["fragments"]
                        for record in response["records"]:
                            values = np.asarray(ledger_vector(record["counts"]))
                            bound = np.asarray(record.get("observable_upper", np.zeros(dim)))
                            counts += w * values / norm
                            missing += (abs(w) + e) * bound / norm
                            errors += e * values / norm
    events_save(dest, dict(values=counts.tolist(), errors=errors.tolist(), missing=missing.tolist(),
                    proposals=points * len(REGIONS) * len(flavours), responses=size if total else 0,
                    ISR=float(integrals[0]/points), FSR=float(integrals[1]/points)))
    print(f"Outside replicate {index}: ISR={integrals[0]/points:.8g}, FSR={integrals[1]/points:.8g}", flush=True)
