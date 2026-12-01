"""Plan, resume and publish distributed MGBW hard table builds."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import json
import errno
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from .config import load, validate
from .hard.h_interpolation import H_QUINTIC_INTERPOLATION
from .hard.k1_accuracy import SCHEME as H_QUADRATURE_SCHEME
from .hard.table_geometry import (
    H_AXES, H_GEOMETRY_AXES, H_INELASTIC_REPRESENTATION, S_AXES, TABLE_FORMAT_VERSION,
    table_filename,
)
from .io.server_runtime import environment
from .table_chunks import STORED_AXES, assemble_kind, fill_rank
from .hard.single_interpolation import SCHEME as S_INTERPOLATION_SCHEME, panel_files
from .hard.single_panels import assemble_panels, build_panel_part, panel_slice, validate_recipe
from .table_inputs import hard_pdf_matches, link_or_copy, read_bundle


RELEASE = Path(__file__).resolve().parents[1]
AXES = {"S": S_AXES, "H": H_AXES}


def read_axes(path, config, *, with_panels=False):
    grid = json.loads(Path(path).read_text(encoding="utf-8"))
    profiles = grid.pop("profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError("Grid profiles must be indexed by Q0 squared")
    width = config["target"]["gbw"]["Q0_sq_GeV2"]
    profile = profiles.get(str(float(width)).removesuffix(".0"), {})
    if not isinstance(profile, dict) or set(profile) - {"S", "H", "S_panels"}:
        raise ValueError(f"Invalid grid profile for Q0 squared = {width:g}")
    for kind in AXES:
        if kind in profile:
            if not isinstance(profile[kind], dict):
                raise ValueError(f"{kind} grid overrides must be an axis dictionary")
            grid[kind].update(profile[kind])
    validate_axes(grid, config)
    recipe = profile.get("S_panels", [])
    validate_recipe(recipe, grid)
    return (grid, recipe) if with_panels else grid


def validate_axes(grid, config):
    if set(grid) != {"flavors", "S", "H"}:
        raise ValueError("Grid must specify exactly flavors, S and H")
    flavors = grid["flavors"]
    if (not isinstance(flavors, list) or not flavors
            or any(type(f) is not int or f not in config["sampling"]["flavors"] for f in flavors)
            or len(set(flavors)) != len(flavors)):
        raise ValueError("Grid flavors must be distinct configured quark PDG codes")
    for table, names in AXES.items():
        if table not in grid:
            continue
        if set(grid[table]) != set(names):
            raise ValueError(f"{table} requires axes {names}")
        for name in names:
            axis = grid[table][name]
            if (not isinstance(axis, list) or not axis
                    or any(type(v) not in (float, int) or not math.isfinite(v) for v in axis)
                    or any(a >= b for a, b in zip(axis, axis[1:]))):
                raise ValueError(f"{table}.{name} must contain increasing finite coordinates")
            lo, hi = axis[0], axis[-1]
            if name in ("XB", "XH"):
                valid = 0 < lo and hi <= config["target"]["gbw"]["x_start"]
            elif name in ("x", "xp", "z"):
                valid = 0 < lo and hi < 1
            elif name == "delta_phi_rad":
                valid = 0 <= lo and hi <= math.pi
            else:
                valid = lo > 0
            if not valid:
                raise ValueError(f"{table}.{name} outside the supported physical domain")
    xp_max = config["run"].get("s_coefficient_xp_max")
    if xp_max is not None and grid["S"]["x"][-1] > xp_max:
        raise ValueError("S.x grid exceeds run.s_coefficient_xp_max")
    return grid


@contextmanager
def workspace_lock(work, shared):
    # Workers hold shared locks. Preparation and publication have exclusive access.
    # The supported native cluster runtime uses POSIX record locks on shared storage.
    if work.is_symlink() or not work.is_dir() or (work / "build.lock").is_symlink():
        raise ValueError(f"Invalid checkpoint directory: {work}")
    if not (work / "plan.json").is_file() or (work / "plan.json").is_symlink():
        raise FileExistsError(f"Unrecognized table checkpoint directory: {work}")
    if os.name == "nt":
        import msvcrt
        with (work / "build.lock").open("r+b") as stream:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_RLCK if shared else msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        with (work / "build.lock").open("r+b") as stream:
            fcntl.flock(stream, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
            yield


def prepare_work(work, plan, dest):
    work.parent.mkdir(parents=True, exist_ok=True)
    if not os.path.lexists(work):
        with TemporaryDirectory(prefix=".prepare-tables-", dir=work.parent) as scratch:
            new = Path(scratch) / "checkpoint"
            new.mkdir()
            (new / "plan.json").write_text(json.dumps(plan, allow_nan=False), encoding="utf-8")
            (new / "build.lock").write_bytes(b"0")
            (new / "build").mkdir()
            try:
                new.rename(work)
            except OSError:
                if not work.is_dir():
                    raise
    with workspace_lock(work, shared=False):
        require_plan(work, plan)
        if dest.exists():
            raise FileExistsError(f"Table bundle already exists: {dest}")
        if (work / "ready").is_file():
            return
        config = plan["config"]
        for base in (config["inputs"]["pdf_data_path"], config["server"]["lhapdf_root"],
                     config["server"]["pythia8_root"]):
            if not Path(base).is_absolute() or not Path(base).is_dir():
                raise ValueError(f"Configure an installed PDF or library directory: {base}")
        build = work / "build"
        if build.is_symlink() or not build.is_dir():
            raise ValueError(f"Invalid checkpoint build directory: {build}")
        server = config["server"]
        cmake = server["cmake_command"]
        env = environment(config)
        subprocess.run([cmake, str(RELEASE), "-DCMAKE_BUILD_TYPE=Release",
                        "-DPYTHIA8_ROOT=" + server["pythia8_root"],
                        "-DLHAPDF_ROOT=" + server["lhapdf_root"]], cwd=build, env=env, check=True)
        subprocess.run([cmake, "--build", ".", "--target", "gbw_coupling", "--",
                        "-j" + str(server["build_jobs"])], cwd=build, env=env, check=True)
        (work / "ready").touch(exist_ok=False)


def require_plan(work, plan):
    path = work / "plan.json"
    if not path.exists():
        raise FileNotFoundError(f"Run build-tables --stage prepare first: {path}")
    old = json.loads(path.read_bytes())
    def defining_inputs(value):
        config = value["config"].copy()
        config.pop("run")
        server = config["server"]
        config["server"] = {key: server[key] for key in ("pythia8_root", "lhapdf_root")}
        return dict(value, config=config)
    if defining_inputs(old) != defining_inputs(plan):
        raise ValueError(f"The grid, configuration or shard count differs from {path}")
    if (work / "build").is_symlink() or not (work / "build").is_dir():
        raise ValueError(f"Invalid checkpoint build directory: {work}")


def part_path(work, rank):
    return work / f"part-{rank:06d}"


def compute_part(work, plan, rank):
    with workspace_lock(work, shared=True):
        require_plan(work, plan)
        if not (work / "ready").is_file():
            raise RuntimeError("The prepare stage did not finish compiling the native kernels")
        part = part_path(work, rank)
        if part.is_symlink():
            raise ValueError(f"Invalid shard directory: {part}")
        if part.is_dir():
            return
        with TemporaryDirectory(prefix=f".rank-{rank}-", dir=work) as scratch:
            staged = Path(scratch) / "part"
            staged.mkdir()
            kinds = ("H",) if "reuse_s" in plan else tuple(STORED_AXES)
            pdf, quadrature = fill_rank(plan["config"], work / "build", plan["grid"], rank,
                                       plan["shards"], staged, kinds=kinds, high_h="H_kernel" in plan)
            panels = panel_slice(plan.get("S_panels", []), rank, plan["shards"])
            if panels:
                build_panel_part(plan["config"], plan["grid"], panels, staged)
            metadata = dict(rank=rank, pdf=pdf, H_quadrature=quadrature)
            (staged / "part.json").write_text(json.dumps(metadata, allow_nan=False), encoding="utf-8")
            # A restarted worker can finish concurrently with the original worker.
            try:
                staged.rename(part)
            except OSError:
                if not part.is_dir():
                    raise


def make_manifest(plan, pdf):
    config, grid = plan["config"], plan["grid"]
    manifest = dict(format_version=TABLE_FORMAT_VERSION, grid=grid,
                axis_order={k: ["flavors"] + list(v) for k, v in AXES.items()},
                H_geometry_axes=list(H_GEOMETRY_AXES), H_representation=H_INELASTIC_REPRESENTATION,
                H_cell_interpolation=H_QUINTIC_INTERPOLATION,
                target=config["target"], hard=config["hard"], pdf=pdf, numerics=config["numerics"])
    return manifest


def check_reused_tables(plan):
    """Validate the inclusive table reused when building a new H grid."""
    from .hard.lookup import HardTables

    source = Path(plan["reuse_s"])
    config = plan["config"]
    metadata = read_bundle(source, config)
    for key in ("flavors", "S"):
        if metadata["grid"][key] != plan["grid"][key]:
            raise ValueError(f"Reused {key} differs from the build plan")
    HardTables(source, config)
    return metadata


def reuse_single(plan, bundle, pdf):
    source = Path(plan["reuse_s"])
    metadata = check_reused_tables(plan)
    if not hard_pdf_matches(metadata["pdf"], pdf, plan["config"]):
        raise ValueError("Reused S was evaluated with a different PDF or coupling")
    version = metadata["format_version"]
    for cells in (False, True):
        original = source / table_filename("S", version, cells=cells)
        link_or_copy(original, bundle / table_filename("S", cells=cells))
    for name in panel_files(metadata):
        link_or_copy(source / name, bundle / name)
    return metadata


def merge_h_quadrature(parts, plan):
    high = plan.get("H_kernel")
    relative = plan["config"]["numerics"]["event_relative"]
    groups = {}
    for name in ("nodes", "centers"):
        levels = Counter()
        above_budget = dps_refinements = above_acceptance = 0
        for record in parts:
            if name in record:
                stats = record[name]
                levels.update(stats["levels"])
                above_budget += stats["above_budget"]
                dps_refinements += stats["dps_refinements"]
                above_acceptance += stats.get("above_acceptance", 0)
        groups[name] = dict(levels=dict(levels), above_budget=above_budget,
                            dps_refinements=dps_refinements)
        if high:
            groups[name]["above_acceptance"] = above_acceptance
    out = dict(scheme=plan["H_quadrature_scheme"], relative_to_finite_inelastic=relative, **groups)
    if high:
        from .hard.h_projection import CONVERGENCE

        out["relative_to_finite_inelastic"] = min(relative, CONVERGENCE)
        out.update(kernel_recipe_sha256=high, convergence_acceptance=CONVERGENCE)
    return out


def publish(work, plan, dest):
    # Temporary output and the final bundle share a filesystem for atomic publication.
    with TemporaryDirectory(prefix=f".{dest.name}.merge-", dir=dest.parent) as scratch:
        temporary = Path(scratch)
        with workspace_lock(work, shared=False):
            require_plan(work, plan)
            parts = [part_path(work, rank) for rank in range(plan["shards"])]
            missing = [p.name for p in parts if not (p / "part.json").is_file()]
            if missing:
                raise ValueError(f"{len(missing)} incomplete table shards, starting with {missing[:8]}")
            if any(p.is_symlink() for p in parts):
                raise ValueError("A table shard directory cannot be a symlink")
            pdf = None
            quadrature = []
            for rank, part in enumerate(parts):
                metadata = json.loads((part / "part.json").read_bytes())
                if metadata["rank"] != rank or (pdf is not None and metadata["pdf"] != pdf):
                    raise ValueError(f"Incompatible shard metadata: {part}")
                pdf = metadata["pdf"]
                quadrature.append(metadata["H_quadrature"])
            h_quadrature = merge_h_quadrature(quadrature, plan)
            grouped = "H_kernel" in plan
            if grouped and any(h_quadrature[tag]["above_acceptance"] for tag in ("nodes", "centers")):
                raise ArithmeticError(f"H integration did not meet the convergence target: {h_quadrature}")
            bundle = temporary / "tables"
            bundle.mkdir()
            reused = None
            if "reuse_s" in plan:
                reused = reuse_single(plan, bundle, pdf)
                assemble_kind(plan["grid"], "H", parts, temporary, bundle, grouped=grouped)
            else:
                for kind in STORED_AXES:
                    assemble_kind(plan["grid"], kind, parts, temporary, bundle, grouped=grouped and kind == "H")
            manifest = make_manifest(plan, pdf)
            if reused is not None and "S_interpolation" in reused:
                manifest["S_interpolation"] = reused["S_interpolation"]
            elif plan.get("S_panels"):
                assemble_panels(plan["S_panels"], parts, bundle)
                manifest["S_interpolation"] = S_INTERPOLATION_SCHEME
            manifest["H_quadrature"] = h_quadrature
            (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
            if dest.exists():
                raise FileExistsError(f"Table bundle already exists: {dest}")
            bundle.rename(dest)
            retired = temporary / "completed"
            retired.mkdir()
            for entry in [*parts, work / "build", work / "ready", work / "plan.json"]:
                entry.rename(retired / entry.name)
            if os.name != "nt":
                (work / "build.lock").rename(retired / "build.lock")
        if os.name == "nt":
            (work / "build.lock").rename(retired / "build.lock")
        try:
            work.rmdir()
        except OSError as exc:
            # A file placed here independently is outside the set owned by this build.
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise


def build_tables(config_path, grid_path, output=None, *, q0_sq=None, stage="all", shards=1,
                 rank=None, workers=1, reuse_s=None, reference_mu0=None, high_h=False):
    if stage not in ("all", "prepare", "worker", "merge"):
        raise ValueError(f"Unknown table build stage {stage!r}")
    if shards < 1 or workers < 1:
        raise ValueError("Shard and worker counts must be positive")
    if stage == "worker":
        if rank is None or not 0 <= rank < shards:
            raise ValueError("--stage worker requires --rank in [0, shards)")
    elif rank is not None:
        raise ValueError("--rank is only used by --stage worker")
    if workers != 1 and stage != "all":
        raise ValueError("--workers is available for the local all stage")
    config = load(config_path)
    if q0_sq is not None:
        config["target"]["gbw"]["Q0_sq_GeV2"] = q0_sq
        validate(config)
    if reference_mu0 is not None:
        config["hard"]["mu0_GeV"] = reference_mu0
        validate(config)
    grid, recipe = read_axes(grid_path, config, with_panels=True)
    width = config["target"]["gbw"]["Q0_sq_GeV2"]
    table_root = RELEASE / "results" / "tables"
    dest = Path(output or table_root / f"{Path(grid_path).stem}_Q0sq{width:g}").resolve()
    if dest == RELEASE or (RELEASE in dest.parents and table_root not in dest.parents):
        raise ValueError("Use results/tables/<name> for tables inside the release")
    if dest.exists():
        raise FileExistsError(f"Choose a new table directory: {dest}")
    work = dest.with_name(f".{dest.name}.parts")
    plan = dict(format_version=TABLE_FORMAT_VERSION, H_quadrature_scheme=H_QUADRATURE_SCHEME,
                config=config, grid=grid, shards=shards)
    if high_h:
        from .hard.h_coordinates import SCHEME
        from .hard.h_projection import kernel_recipe

        plan["H_kernel"] = kernel_recipe()
        plan["H_quadrature_scheme"] = SCHEME
    if reuse_s is not None:
        source = Path(reuse_s).resolve()
        metadata = json.loads((source / "manifest.json").read_bytes())
        for key in ("flavors", "S"):
            grid[key] = metadata["grid"][key]
        validate_axes(grid, config)
        plan["reuse_s"] = str(source)
        if stage in ("all", "prepare"):
            check_reused_tables(plan)
    elif recipe:
        plan["S_panels"] = recipe
    if stage in ("all", "prepare"):
        prepare_work(work, plan, dest)
    elif not work.is_dir():
        raise FileNotFoundError(f"Run build-tables --stage prepare first: {work}")
    if stage == "worker":
        compute_part(work, plan, rank)
        return part_path(work, rank)
    if stage == "all":
        with ProcessPoolExecutor(max_workers=min(shards, workers),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(compute_part, work, plan, i) for i in range(shards)]
            for job in jobs:
                job.result()
    if stage in ("all", "merge"):
        publish(work, plan, dest)
        return dest
    return work
