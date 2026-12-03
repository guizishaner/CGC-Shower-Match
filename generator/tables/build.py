"""Construct inclusive and inelastic hard tables in worker shards."""

import errno
import itertools
import json
import math
import multiprocessing
import numpy as np
import os
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from scipy.special import expit
from tempfile import TemporaryDirectory

from generator.config import configure, load as config_load, validate
from generator.hard.coefficients import HardTableCoefficients
from generator.kernels.four_point import AdaptiveFourPoint, SCHEME as K1_ACCURACY_SCHEME
from generator.programs import environment
from generator.tables import (
    H_AXES,
    H_CELL_DTYPE,
    H_GEOMETRY_AXES,
    H_INELASTIC_DTYPE,
    H_INELASTIC_FIELD,
    H_INELASTIC_REPRESENTATION,
    S_AXES,
    S_FIELDS,
    TABLE_FORMAT_VERSION,
    table_filename,
)
from generator.tables.read import (
    ERROR_FIELDS,
    H_QUINTIC_INTERPOLATION,
    InelasticInterpolation,
    PANEL_FILE,
    SCHEME as SINGLE_SCHEME,
    axis_map,
    hard_pdf_matches,
    link_or_copy,
    load_panel_arrays,
    panel_files,
    polynomial,
    read_bundle,
)

HOLDOUTS = np.array(((.16, .61, .82), (.37, .16, .54), (.57, .78, .18), (.82, .37, .69)))


def validate_recipe(recipe, grid):
    if not isinstance(recipe, list):
        raise ValueError("S_panels must be a list of [flavour, p index, x index, XB index, order]")
    seen = set()
    for entry in recipe:
        if (not isinstance(entry, list) or len(entry) != 5 or any(type(i) is not int for i in entry)):
            raise ValueError(f"Invalid S panel entry {entry!r}")
        pdg, *indices, order = entry
        key = tuple(entry[:4])
        if (order not in (4, 6) or pdg not in grid["flavors"] or key in seen
                or any(not 0 <= i < len(grid["S"][name]) - 1 for name, i in zip(S_AXES, indices))):
            raise ValueError(f"Invalid or duplicate S panel entry {entry!r}")
        seen.add(key)


def evaluate_panel(single, bounds, order):
    bounds = np.asarray(bounds, dtype=float)
    mapped = [np.linspace(lo, hi, order) for lo, hi in axis_map(*bounds)]
    nodes = [inv(axis) for inv, axis in zip((np.exp, expit, np.exp), mapped)]
    for axis, pair in zip(nodes, bounds):
        axis[0], axis[-1] = pair
    # The cell to the left of a PDF threshold uses the left-hand limit.
    if nodes[0][-1] in (1.51, 4.92):
        nodes[0][-1] -= 128 * math.ulp(nodes[0][-1])

    def coefficients(coords):
        row = single(*map(float, coords))
        return [row[k] for k in S_FIELDS], [row[k] if k else 0.0 for k in ERROR_FIELDS]

    shape = (order, order, order, len(S_FIELDS))
    values, errors = np.empty(shape), np.empty(shape)
    for index in itertools.product(range(order), repeat=3):
        values[index], errors[index] = coefficients(axis[i] for axis, i in zip(nodes, index))
    probes = [inv(axis[0] + fraction * (axis[-1] - axis[0]))
              for inv, axis, fraction in zip((np.exp, expit, np.exp), mapped, HOLDOUTS.T)]
    weights = [np.array([[w for _, w in polynomial(axis, p, range(order))] for p in coordinates])
               for axis, coordinates in zip(mapped, axis_map(*probes))]
    predictions = np.einsum("ij,ik,il,jklf->if", *weights, values)
    reference, reference_error = map(np.asarray, zip(*(coefficients(p) for p in zip(*probes))))
    residual = np.max(abs(predictions - reference) + reference_error, axis=0)
    if (not all(np.isfinite(a).all() for a in (values, errors, reference, reference_error, residual))
            or np.any(errors < 0) or np.any(reference_error < 0)):
        raise ArithmeticError("Invalid coefficient or quadrature error in S interpolation panel")
    return values, errors, residual


def build_panel_part(config, grid, entries, path):
    @lru_cache(None)
    def evaluator(pdg):
        return HardTableCoefficients(config, pdg).single

    cells = np.array([row[:4] for row in entries], dtype=np.int32)
    orders = np.array([row[4] for row in entries], dtype=np.int32)
    values = np.zeros((len(entries), 6, 6, 6, len(S_FIELDS)))
    errors = np.zeros_like(values)
    residuals = np.empty((len(entries), len(S_FIELDS)))
    for i, (pdg, *indices, order) in enumerate(entries):
        bounds = [grid["S"][name][j:j+2] for name, j in zip(S_AXES, indices)]
        data = evaluate_panel(evaluator(pdg), bounds, order)
        values[i, :order, :order, :order], errors[i, :order, :order, :order], residuals[i] = data
    np.savez_compressed(path / PANEL_FILE, cells=cells, orders=orders, values=values,
                        errors=errors, residuals=residuals)


def panel_slice(entries, rank, shards):
    return entries[len(entries) * rank // shards : len(entries) * (rank + 1) // shards]


def assemble_panels(entries, parts, bundle):
    names = ("cells", "orders", "values", "errors", "residuals")
    chunks = {name: [] for name in names}
    for rank, part in enumerate(parts):
        rows = panel_slice(entries, rank, len(parts))
        if rows:
            arrays = load_panel_arrays(part / PANEL_FILE)
            if not np.array_equal(np.column_stack(arrays[:2]), rows):
                raise ValueError(f"S panel coordinates differ from the build plan in {part}")
            for name, array in zip(names, arrays):
                chunks[name].append(array)
    np.savez_compressed(bundle / PANEL_FILE, **{name: np.concatenate(data) for name, data in chunks.items()})


STORED_AXES = {"S": S_AXES, "H": H_GEOMETRY_AXES}


S_DTYPE = [(name, "<f8") for name in ("Born", "Nq", "Nq_error", "Ng", "Ng_error")]


S_CELL_DTYPE = [(name, "<f8") for name in S_FIELDS]


NODE_DTYPES = {"S": S_DTYPE, "H": H_INELASTIC_DTYPE}


CELL_DTYPES = {"S": S_CELL_DTYPE, "H": H_CELL_DTYPE}


def grid_axes(grid, kind, centers=False):
    axes = [np.asarray(grid[kind][name], dtype=np.float64) for name in STORED_AXES[kind]]
    if not centers:
        return axes
    midpoint = lambda a: 0.5 * (a[:-1] + a[1:])
    return [midpoint(axis) if len(axis) > 1 else axis for axis in axes]


def partition(size, rank, shards):
    return size * rank // shards, size * (rank + 1) // shards


def chunk_layout(kind, axes, nf, rank, shards):
    shape = tuple(map(len, axes))
    size = math.prod(shape)
    lo, hi = partition(size, rank, shards)
    if kind == "S":
        return lo, hi, (nf, hi - lo)
    return lo, hi, (hi - lo,)


def h_slices(axes, rank, shards):
    return partition(len(axes[0]) * len(axes[3]), rank, shards)


def fill_h_slices(grid, centers, rank, shards, target, four_point):
    from generator.kernels.four_point import CONVERGENCE
    from generator.kernels.four_point import CUTS

    p, q, phi, x = grid_axes(grid, "H", centers)
    lo, hi = h_slices((p, q, phi, x), rank, shards)
    shape = (hi - lo, len(q), len(phi))
    output = np.lib.format.open_memmap(target, mode="w+", dtype=H_INELASTIC_DTYPE, shape=shape)
    levels = Counter()
    above_budget = above_acceptance = dps_refinements = 0
    q_points = np.repeat(q, len(phi))
    phi_points = np.tile(phi, len(q))
    for slot in range(lo, hi):
        j, i = divmod(slot, len(p))
        try:
            value, error, bands, dps_refined = four_point.batch(p[i], q_points, phi_points, x[j])
        except (ArithmeticError, ValueError) as exc:
            raise ArithmeticError(f"H projection at p1={p[i]:g}, XH={x[j]:.16g}: {exc}") from exc
        output[slot-lo][H_INELASTIC_FIELD] = value.reshape(shape[1:])
        output[slot-lo]["W4_error"] = error.reshape(shape[1:])
        for band, count in enumerate(np.bincount(bands)):
            if count:
                levels[f"m{CUTS[band]}"] += int(count)
        above_budget += int(np.count_nonzero(error > four_point.relative * abs(value)))
        above_acceptance += int(np.count_nonzero(error > CONVERGENCE * abs(value)))
        dps_refinements += int(np.count_nonzero(dps_refined))
    output.flush()
    return dict(levels=dict(levels), above_budget=above_budget,
                dps_refinements=dps_refinements, above_acceptance=above_acceptance)


def fill_chunk(config, build, grid, kind, centers, rank, shards, target, evaluators, four_point):
    axes = grid_axes(grid, kind, centers)
    lo, hi, shape = chunk_layout(kind, axes, len(evaluators), rank, shards)
    dtype = S_CELL_DTYPE if kind == "S" and centers else NODE_DTYPES[kind]
    output = np.lib.format.open_memmap(target, mode="w+", dtype=dtype, shape=shape)
    levels = Counter()
    above_budget = dps_refinements = 0
    dimensions = tuple(map(len, axes))
    for index in range(lo, hi):
        multi = np.unravel_index(index, dimensions)
        coords = tuple(axis[i] for axis, i in zip(axes, multi))
        try:
            if kind == "H":
                result = four_point.evaluate(coords)
                output[index-lo] = result.value, result.error
                levels[result.level] += 1
                above_budget += not result.within_budget
                dps_refinements += result.dps_order > 32
            else:
                for row, evaluator in enumerate(evaluators):
                    estimate = evaluator.single(*coords)
                    if not all(math.isfinite(v) for v in estimate.values()):
                        raise ArithmeticError(f"Nonfinite PDG {evaluator.pdf.pdg} coefficient")
                    output[row, index-lo] = tuple(estimate[f] for f in output.dtype.names)
        except (ArithmeticError, RuntimeError, ValueError) as exc:
            raise ValueError(f"{kind} at {coords}: {exc}") from exc
    output.flush()
    if kind == "H":
        return dict(levels=dict(levels), above_budget=above_budget, dps_refinements=dps_refinements)


def fill_rank(config, build, grid, rank, shards, output, *, kinds=tuple(STORED_AXES), high_h=False):
    configure(validate(config))
    os.environ["GBW_COUPLING_LIBRARY"] = str(build / "lib" / "libgbw_coupling.so")
    flavors = grid["flavors"] if "S" in kinds else grid["flavors"][:1]
    evaluators = [HardTableCoefficients(config, pdg) for pdg in flavors]
    four_point = None
    if "H" in kinds:
        if high_h:
            from generator.kernels.four_point import HighFourPoint

            four_point = HighFourPoint(config)
        else:
            four_point = AdaptiveFourPoint(config)
    quadrature = {}
    for kind in kinds:
        if kind == "H" and high_h:
            quadrature["nodes"] = fill_h_slices(grid, False, rank, shards, output / "H.npy", four_point)
            if any(len(axis) > 1 for axis in grid_axes(grid, kind)):
                quadrature["centers"] = fill_h_slices(grid, True, rank, shards, output / "H_centers.npy", four_point)
            continue
        counts = fill_chunk(config, build, grid, kind, False, rank, shards,
                            output / f"{kind}.npy", evaluators, four_point)
        if kind == "H":
            quadrature["nodes"] = counts
        if any(len(axis) > 1 for axis in grid_axes(grid, kind)):
            counts = fill_chunk(config, build, grid, kind, True, rank, shards,
                                output / f"{kind}_centers.npy", evaluators, four_point)
            if kind == "H":
                quadrature["centers"] = counts
    metadata = evaluators[0].pdf.provenance.copy()
    metadata.pop("quark_pdg", None)
    return metadata, quadrature


def collect(grid, kind, centers, parts, dest, *, grouped=False):
    axes = grid_axes(grid, kind, centers)
    nf = len(grid["flavors"])
    shape = tuple(map(len, axes))
    dtype = S_CELL_DTYPE if kind == "S" and centers else NODE_DTYPES[kind]
    full_shape = (nf, *shape) if kind == "S" else shape
    array = np.lib.format.open_memmap(dest, mode="w+", dtype=dtype, shape=full_shape)
    if kind == "S":
        flat = array.reshape(nf, -1)
    else:
        flat = array.ravel()
    for rank, part in enumerate(parts):
        chunk = part / (f"{kind}_centers.npy" if centers else f"{kind}.npy")
        raw = np.load(chunk, mmap_mode="r", allow_pickle=False)
        if grouped:
            lo, hi = h_slices(axes, rank, len(parts))
            expected = (hi-lo, *shape[1:3])
            if raw.shape != expected or raw.dtype != array.dtype:
                raise ValueError(f"Invalid H slice shape or type in {chunk}")
            for slot in range(lo, hi):
                j, i = divmod(slot, shape[0])
                array[i, :, :, j] = raw[slot-lo]
            continue
        lo, hi, expected = chunk_layout(kind, axes, nf, rank, len(parts))
        if raw.shape != expected or raw.dtype != array.dtype:
            raise ValueError(f"Invalid chunk shape or type in {chunk}")
        if kind == "S":
            flat[:, lo:hi] = raw
        else:
            flat[lo:hi] = raw
    array.flush()
    return array


def corner_mean(nodes, plane):
    slab = nodes[plane:plane + 2]
    for dim, length in enumerate(slab.shape):
        if length > 1:
            left = [slice(None)] * slab.ndim
            right = left.copy()
            left[dim], right[dim] = slice(None, -1), slice(1, None)
            slab = 0.5 * (slab[tuple(left)] + slab[tuple(right)])
    return slab[0]


def assemble_kind(grid, kind, parts, scratch, bundle, *, grouped=False):
    nodes = collect(grid, kind, False, parts, bundle / table_filename(kind), grouped=grouped)
    shape = tuple(len(a) for a in grid_axes(grid, kind, centers=True))
    nf = len(grid["flavors"])
    full_shape = (nf, *shape) if kind == "S" else shape
    errors = np.lib.format.open_memmap(bundle / table_filename(kind, cells=True), mode="w+",
                                       dtype=CELL_DTYPES[kind], shape=full_shape)
    if all(len(a) == 1 for a in grid_axes(grid, kind)):
        errors.fill(0)
        errors.flush()
        return 0.
    centers = collect(grid, kind, True, parts, scratch / f"{kind}_centers.npy", grouped=grouped)
    interpolation = None
    if kind == "H":
        reader = InelasticInterpolation(grid_axes(grid, "H"), nodes)
        interpolation = reader.cell_centers(grid_axes(grid, "H", centers=True))
    for plane in range(shape[0]):
        if kind == "H":
            errors["residual"][plane] = np.abs(centers[H_INELASTIC_FIELD][plane] - interpolation[plane])
            errors["center_error"][plane] = centers["W4_error"][plane]
        else:
            for row, field in itertools.product(range(nf), S_FIELDS):
                errors[field][row, plane] = np.abs(
                    centers[field][row, plane] - corner_mean(nodes[field][row], plane))
    errors.flush()
    fields = [errors[f] for f in errors.dtype.names] if errors.dtype.names else [errors]
    for field in fields:
        if not math.isfinite(float(np.max(field))):
            raise ArithmeticError(f"Nonfinite {kind} midpoint residual")


RELEASE = Path(__file__).resolve().parents[2]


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
    from generator.tables.read import HardTables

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
        from generator.kernels.four_point import CONVERGENCE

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
                manifest["S_interpolation"] = SINGLE_SCHEME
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
    config = config_load(config_path)
    configure(config)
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
    plan = dict(format_version=TABLE_FORMAT_VERSION, H_quadrature_scheme=K1_ACCURACY_SCHEME,
                config=config, grid=grid, shards=shards)
    if high_h:
        from generator.kernels.coordinate import SCHEME as H_SCHEME
        from generator.kernels.four_point import kernel_recipe

        plan["H_kernel"] = kernel_recipe()
        plan["H_quadrature_scheme"] = H_SCHEME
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
