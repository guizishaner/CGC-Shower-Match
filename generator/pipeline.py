"""Prepare configured inputs and generate complete correlated hard draws."""

from pathlib import Path
import os
import time

import mpmath as mp

from .config import load, response_seed_layout, validate
from .io.events import read, save
from .io.model import fragmentation, parameters
from .io.server_runtime import environment, execute
from .table_inputs import bind_inputs, read_bundle


SHOWER_SEQUENCE = "quark_joint_IF_gluon_FSR_H_PB_joint_IF"
MATCHING = "local_real_and_direct_outside"


def open_run(path, *, for_analysis=False):
    path = Path(path).resolve()
    return path, validate(read(path / "CONFIG.json"), require_environment=not for_analysis,
                          for_analysis=for_analysis)


def prepare(config_path, output, *, tables, q0_sq=None, lanes=None):
    from hashlib import sha256
    from math import ceil

    from .hard.coordinate_cache import directory as kernel_directory
    from .hard.confirmed.physical_x import PHYSICAL_SCHEME_ID
    from .sampling.proposals import bank

    config = load(config_path)
    if lanes is not None and lanes < 1:
        raise ValueError("The number of event shards must be positive")
    if q0_sq is not None:
        config["target"]["gbw"]["Q0_sq_GeV2"] = q0_sq
    output = Path(output).resolve()
    source = Path(__file__).resolve().parents[1]
    if output.is_relative_to(source) and source / "results" / "runs" not in output.parents:
        raise ValueError("Inside the release, write each run under results/runs/<name>")
    config["run"]["output_root"] = str(output.parent)
    config["run"]["kernel_cache"] = str(kernel_directory())
    validate(config, require_environment=True)
    if output.exists():
        raise FileExistsError(output)
    directory = Path(tables).resolve()
    metadata = read_bundle(directory, config)
    h_recipe = metadata.get("H_quadrature", {}).get("kernel_recipe_sha256")
    if h_recipe is not None:
        from .hard.h_projection import kernel_recipe

        if kernel_recipe() != h_recipe:
            raise ValueError("The run's H coordinate recipe differs from its hard table")
    for name in ("k1_coarse", "k1_fine", "k1_refined", "angular_geometry"):
        path = kernel_directory() / (name + ".npz")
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
    save(output / "CONFIG.json", config)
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
    save(output / "DRAWS.json", draws)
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
    save(output / "PLAN.json", plan)
    lanes = min(len(draws), lanes or ceil(len(draws) / server["draws_per_task"]))
    for lane in range(lanes):
        save(output / "draw_shards" / f"{lane:04}.json", draws[lane::lanes])
    save(output / "PREPARED.json", dict(lanes=lanes,
        common_kinematics_sha256=sha256((output / "DRAWS.json").read_bytes()).hexdigest()))
    return output


def activate(run, config):
    from .runtime import configure

    configure(config)
    os.environ["GBW_CONFIG"] = str(run / "CONFIG.json")
    os.environ["GBW_NATIVE_PARAMETERS"] = str(run / "native_parameters.tsv")
    os.environ["GBW_COUPLING_LIBRARY"] = str(run / "build/lib/libgbw_coupling.so")
    os.environ["GBW_KERNEL_CACHE"] = config["run"]["kernel_cache"]
    os.environ.update(environment(config))


def point(run, config, draw, plan, tables, pdf):
    from .io.requests import requests, run_response

    output = run / "points" / draw["key"]
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    save(output / "DRAW.json", draw)
    mp.mp.dps = config["numerics"]["working_digits"]
    states, hard = requests(draw, pdf, config, plan, output, tables)
    save(output / "HARD.json", hard)
    save(output / "REQUESTS.json", states)
    responses = []
    for state_index, state in enumerate(states):
        for history in range(plan["histories"]):
            folder = output / "responses" / state["key"] / f"{history:02}"
            response = run_response(draw, state, state_index, history, folder, plan, hard)
            responses.append(response)
    save(output / "RESPONSES.json", responses)
    save(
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


def worker(run, task=0):
    from .campaign import events

    events(run, task)
