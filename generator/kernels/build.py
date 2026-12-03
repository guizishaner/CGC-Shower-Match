"""Build, shard and publish coordinate and gluon kernel caches."""

import json
import math
import numpy as np
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from scipy.special import j0, jv, k1
from tempfile import TemporaryDirectory

from generator.kernels.coordinate import (
    BASE as H_BASE,
    CACHE_NAME as H_CACHE_NAME,
    CoordinateIntegral,
    CoordinatePlan,
    LEVELS as COORDINATE_LEVELS,
    MAX_MODE as H_MAX_MODE,
    SOURCE as COORDINATE_SOURCE,
    directory,
    save_npz,
)
from generator.kernels.four_point import four_point_rules, hankel_weights, refined_rules
from generator.kernels.inclusive import adjoint, fundamental, panels, rule as k1_inclusive_rule

COORDINATE_RECIPE = COORDINATE_SOURCE / "configs/mgbw_coordinate_grid.json"


KERNELS = COORDINATE_SOURCE / "event_evolution/kernels/CMakeLists.txt"


def build_kernel(target, destination):
    """Compile one target of event_evolution/kernels and move it atomically into place."""
    cmake = os.environ.get("CMAKE", "cmake")
    with TemporaryDirectory(dir=Path(destination).parent) as build:
        subprocess.run([cmake, "-S", str(COORDINATE_SOURCE / "event_evolution/kernels"), "-B", build,
                        "-DCMAKE_BUILD_TYPE=", "-DCMAKE_CXX_FLAGS="], check=True)
        subprocess.run([cmake, "--build", build, "--target", target], check=True)
        (Path(build) / f"{target}.so").replace(destination)


def coordinate_prepare(dest, spec, shards):
    """Initialize a shareable build and compile its standalone quadrature library."""
    if shards < 1:
        raise ValueError("The number of coordinate shards must be positive")
    work = dest / "coordinate_work"
    work.mkdir(parents=True, exist_ok=True)
    cpp = COORDINATE_SOURCE / "event_evolution/src/coordinate_kernel.cpp"
    header = COORDINATE_SOURCE / "event_evolution/include/coordinate_kernel.hpp"
    plan = dict(recipe=json.loads(Path(spec).read_bytes()), shards=shards,
                implementation=sha256(cpp.read_bytes() + header.read_bytes() + KERNELS.read_bytes()
                                      + Path(__file__).read_bytes()
                                      + (COORDINATE_SOURCE / "generator/kernels/coordinate.py").read_bytes()).hexdigest())
    path = work / "plan.json"
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError("Resume the coordinate build with the same source, grid and shard count")
    lib = work / "coordinate.so"
    if not lib.is_file():
        build_kernel("coordinate", lib)
    if not path.exists():
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(plan, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)
    return work, plan


def coordinate_worker(dest, rank):
    """Evaluate the disjoint displacement rows assigned to one worker."""
    work = dest / "coordinate_work"
    plan = json.loads((work / "plan.json").read_bytes())
    library = work / "coordinate.so"
    if not 0 <= rank < plan["shards"]:
        raise ValueError("The coordinate worker rank is outside its plan")
    for name in COORDINATE_LEVELS:
        spec = plan["recipe"][name]
        refined = name == "refined"
        r = np.asarray(spec["r"])
        engine = CoordinateIntegral(library, spec["modes"], spec["theta"], spec["split_scale"])
        if refined:
            old_r = np.asarray(spec["old_tail_r"])
            control = CoordinateIntegral(library, spec["modes"], spec["control_theta"], spec["split_scale"])
        for i in range(rank, len(spec["d"]), plan["shards"]):
            row = work / name / f"{i:04}.npz"
            if row.exists():
                continue
            d = spec["d"][i]
            values = engine.modes(d, r, spec["inner"], orthogonal=refined)
            if refined:
                old = engine.modes(d, old_r, spec["inner"], orthogonal=True)
                anchor = old_r[[0, len(old_r) // 2, -1]]
                high = control.modes(d, anchor, spec["control_inner"], orthogonal=True)
                delta = 2 * np.max(np.abs(high - old[[0, len(old_r) // 2, -1]]), axis=0)
                save_npz(row, values=values, old_tail=old, error=delta)
            else:
                save_npz(row, values=values)
            print(f"{name}: displacement {i+1}/{len(spec['d'])}", flush=True)


def coordinate_merge(dest):
    """Publish the nested Hankel kernels from all completed rows."""
    work = dest / "coordinate_work"
    recipe = json.loads((work / "plan.json").read_bytes())["recipe"]
    for key, spec in recipe.items():
        result, old_tail, error = [], [], []
        for i in range(len(spec["d"])):
            with np.load(work / key / f"{i:04}.npz", allow_pickle=False) as row:
                result.append(row["values"])
                if key == "refined":
                    old_tail.append(row["old_tail"])
                    error.append(row["error"])
        target = dest / f"k1_{key}.npz"
        axes = dict(d=spec["d"], r=spec["r"], split_scale=spec["split_scale"])
        if key == "refined":
            axes.update({s: spec[s] for s in ("half_d", "half_r", "quarter_r", "old_tail_r")})
            save_npz(target, **axes, modes=np.stack(result).transpose(2, 0, 1),
                     old_tail_modes=np.stack(old_tail).transpose(2, 0, 1),
                     anchor_mode_error=np.max(error, axis=0), theta_projection=[spec["theta"]] * 3,
                     tail_control_theta=spec["control_theta"])
        else:
            save_npz(target, **axes, coefficients=np.stack(result), theta_order=spec["theta"])


def coordinate_build(dest, *, spec=COORDINATE_RECIPE, stage="all", shards=1, rank=None, workers=1):
    dest = Path(dest).resolve()
    if stage in ("all", "prepare"):
        coordinate_prepare(dest, spec, shards)
    if stage == "worker":
        coordinate_worker(dest, rank)
    if stage == "all":
        if workers == 1:
            for i in range(shards):
                coordinate_worker(dest, i)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(coordinate_worker, [dest] * shards, range(shards)))
    if stage in ("all", "merge"):
        coordinate_merge(dest)
    return dest


H_RECIPE = COORDINATE_SOURCE / "configs/mgbw_h_coordinate_grid.json"


def h_prepare(root, shards, identity):
    work = root / "h_coordinate_work"
    work.mkdir(parents=True, exist_ok=True)
    cpp = COORDINATE_SOURCE / "event_evolution/src/coordinate_kernel.cpp"
    header = COORDINATE_SOURCE / "event_evolution/include/coordinate_kernel.hpp"
    source_hash = sha256(cpp.read_bytes() + header.read_bytes() + KERNELS.read_bytes()
                         + Path(__file__).read_bytes() + (COORDINATE_SOURCE / "generator/kernels/coordinate.py").read_bytes())
    plan = dict(recipe=identity, shards=shards, implementation=source_hash.hexdigest())
    path = work / "plan.json"
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError("Resume the H coordinate build with the same recipe, source and rank count")
    lib = work / "coordinate.so"
    if not path.exists():
        with TemporaryDirectory(dir=work) as name:
            build_kernel("coordinate_no_contract", lib)
            candidate = Path(name) / "plan.json"
            candidate.write_text(json.dumps(plan, allow_nan=False) + "\n", encoding="utf-8")
            candidate.replace(path)
    return work


def h_worker(work, plan, shards, rank):
    engines = {}
    for group, (rule, ids) in enumerate(zip(plan.rules, plan.tasks(shards, rank), strict=True)):
        if not len(ids):
            continue
        target = work / f"part-{rank:05d}-{group:02d}.npz"
        if target.is_file():
            continue
        degree, theta, inner, high, _ = rule
        key = (degree, theta)
        if key not in engines:
            engines[key] = CoordinateIntegral(work / "coordinate.so", degree, theta, plan.split_scale)
        first = H_BASE + 1 if high else 0
        last = degree + 1 if high else H_BASE + 1
        result = np.empty((len(ids), last - first))
        di, ri = np.divmod(ids, len(plan.r))
        for i in np.unique(di):
            keep = di == i
            values = engines[key].modes(plan.d[i], plan.r[ri[keep]], inner, orthogonal=True)
            result[keep] = values[:, first:last]
        save_npz(target, ids=ids, values=result)
        print(f"H coordinate rank {rank} rule {group}: {len(ids)} points", flush=True)


def h_merge(root, work, plan, shards, identity):
    # A build product becomes visible only after all groups are assembled.
    with TemporaryDirectory(dir=root, prefix=".coordinate-h-") as scratch:
        staged = Path(scratch) / H_CACHE_NAME
        staged.mkdir()
        field = np.lib.format.open_memmap(staged / "coefficients.npy", mode="w+", dtype=np.float64,
                                          shape=(H_MAX_MODE + 1, len(plan.d)*len(plan.r)))
        field.fill(0)
        for group, (degree, _, _, high, extension) in enumerate(plan.rules):
            first = H_BASE + 1 if high else 0
            last = degree + 1 if high else H_BASE + 1
            for rank in range(shards):
                ids = plan.shuffled[group][rank::shards]
                if not len(ids):
                    continue
                with np.load(work / f"part-{rank:05d}-{group:02d}.npz", allow_pickle=False) as result:
                    if not np.array_equal(result["ids"], ids):
                        raise ValueError(f"Misplaced H coordinate shard {rank}/{group}")
                    values = result["values"]
                if values.shape != (len(ids), last - first) or not np.isfinite(values).all():
                    raise ArithmeticError(f"Incomplete H coordinate shard {rank}/{group}")
                if extension:
                    masks = np.arange(first, last)[:, None] > plan.coverage[ids]
                    field[first:last, ids] += np.where(masks, values.T, 0)
                else:
                    field[first:last, ids] = values.T
        field.flush()
        del field
        build_kernel("projection", staged / "projection.so")
        save_npz(staged / "geometry.npz", d=plan.d, r=plan.r, d_prior=plan.d_prior, r_prior=plan.r_prior,
                 split_scale=plan.split_scale, recipe=identity, exterior=plan.exterior,
                 exterior_from=plan.coverage[plan.exterior] + 1)
        staged.rename(root / H_CACHE_NAME)


def h_build(root, *, spec=H_RECIPE, stage="all", shards=1, rank=None, workers=1):
    raw = Path(spec).read_bytes()
    identity = sha256(raw).hexdigest()
    recipe = json.loads(raw)
    plan = CoordinatePlan(recipe)
    work = root / "h_coordinate_work"
    if (root / H_CACHE_NAME).exists():
        raise FileExistsError(root / H_CACHE_NAME)
    if stage in ("all", "prepare"):
        h_prepare(root, shards, identity)
    if stage in ("worker", "merge"):
        saved = json.loads((work / "plan.json").read_bytes())
        if (saved["recipe"], saved["shards"]) != (identity, shards):
            raise ValueError("H coordinate worker must use the prepared recipe and rank count")
    if stage == "worker":
        h_worker(work, plan, shards, rank)
    if stage == "all":
        if workers == 1:
            for i in range(shards):
                h_worker(work, plan, shards, i)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(h_worker, work, plan, shards, i) for i in range(shards)]
                for job in jobs:
                    job.result()
    if stage in ("all", "merge"):
        h_merge(root, work, plan, shards, identity)


def dimensionless_axis():
    return np.unique(np.concatenate([np.linspace(lo, hi, n + 1) for lo, hi, n in
                                     ((0, 3, 60), (3, 8, 60), (8, 16, 56), (16, 52, 128))]))


def transform_average(a, bs, mesh):
    """Apply Graf's addition identity to the outer Hankel transform."""
    cap = min(mesh.modes, math.ceil(a*mesh.r[-1] + 24))
    d = hankel_weights(mesh.d, a, cap, mesh.axis_d)
    left = np.einsum("md,mdr->mr", d, mesh.coefficients[:cap+1], optimize=True)
    modes = np.arange(cap+1)
    phase = (-1.)**modes
    phase[1:] *= 2
    lo, hi = mesh.r[:-1], mesh.r[1:]
    subdivisions = np.maximum(1, np.ceil((a+float(np.max(bs)))*(hi-lo)/math.pi).astype(int))
    indices = np.repeat(np.arange(len(lo)), subdivisions)
    subindex = np.arange(len(indices)) - np.repeat(np.cumsum(subdivisions)-subdivisions, subdivisions)
    step = (hi-lo)[indices]/subdivisions[indices]
    x, w = k1_inclusive_rule(9)
    r = (lo[indices,None] + step[:,None]*(subindex[:,None]+x)).ravel()
    measure = (step[:,None]*w).ravel()*r/(4*math.pi**2)
    averages = np.sum(jv(modes[:,None], a*r) * (left @ mesh.axis_r(r).T) * phase[:,None], axis=0)
    return j0(bs[:,None]*r) @ (measure*averages)


def companion_setup(bs, split, order):
    nmax = 42/split
    edges = [0., .0002, .002, .02, .1, .25, .5, .75, 1., 1.25, 1.5, *np.arange(2.,nmax,1.), nmax]
    n, w = panels(edges, order)
    th, tw = panels(np.pi*np.array([0., .002, .008, .025, .06, .13, .26, .5, .75, 1.]), order)
    avg = np.empty((len(bs), len(n)))
    tw /= np.pi
    sin2 = np.sin(th/2)**2
    for i in range(0, len(bs), 12):
        b = bs[i:i+12,None,None]
        actual = (b-n[None,:,None])**2 + 4*b*n[None,:,None]*sin2
        avg[i:i+12] = adjoint(actual) @ tw
    return n, 2*np.pi*w/n, split*n*k1(split*n), avg


def companion_average(a, bs, prepared):
    """Integrate the finite DPS companion with the reference mu/sqrt(beta)=1."""
    n, w, damping, avg = prepared
    fa = (1+a*a+n*n)/(np.pi*((1+(a-n)**2)*(1+(a+n)**2))**1.5)
    ref = fundamental(a*a)*adjoint(bs*bs)
    return (fa*damping*avg - ref[:,None]*(n < 1)) @ w


def setup(root):
    bs = dimensionless_axis()
    split = four_point_rules()[1].split_scale
    lo = companion_setup(bs, split, 16)
    hi = companion_setup(bs, split, 32)
    save_npz(root / "angular_companion.npz", axis=bs, **{
        tag+str(i): value for tag, parts in (("lo",lo), ("hi",hi)) for i,value in enumerate(parts)
    })


def gluon_worker(root, index, count):
    ladder = refined_rules()
    fine, tail = ladder.rules[3:]
    target = root / "angular_rows"
    target.mkdir(exist_ok=True)
    with np.load(root / "angular_companion.npz") as cache:
        bs = cache["axis"]
        lo = [cache["lo"+str(i)] for i in range(4)]
        hi = [cache["hi"+str(i)] for i in range(4)]
    for i in range(index, len(bs), count):
        dest = target / f"{i:03}.npz"
        if dest.exists():
            continue
        a = bs[i]
        c0 = transform_average(a, bs, fine)
        c1 = transform_average(a, bs, tail)
        d0, d1 = companion_average(a, bs, lo), companion_average(a, bs, hi)
        save_npz(dest, values=np.stack([c1+d1, 2*(abs(c1-c0)+abs(d1-d0))]))


def gluon_merge(root):
    axis = dimensionless_axis()
    data = []
    for i in range(len(axis)):
        with np.load(root / "angular_rows" / f"{i:03}.npz", allow_pickle=False) as row:
            data.append(row["values"])
    rows = np.stack(data, axis=1)
    if not np.isfinite(rows).all():
        raise ArithmeticError("A projected geometry entry is not finite")
    save_npz(root / "angular_geometry.npz", axis=axis, mean=rows[0], mesh_radius=rows[1])


@lru_cache(maxsize=2)
def load_path(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in ("axis", "mean", "mesh_radius")}


def load():
    path = directory() / "angular_geometry.npz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing. Run build-kernels --part gluon.")
    return load_path(path)


def gluon_build(root, stage, shards, rank, workers):
    if stage in ("all", "prepare"):
        setup(root)
        save_npz(root / "angular_plan.npz", shards=shards)
    with np.load(root / "angular_plan.npz", allow_pickle=False) as plan:
        count = int(plan["shards"])
    if stage == "worker":
        if not 0 <= rank < count:
            raise ValueError("The gluon kernel worker rank is outside its plan")
        gluon_worker(root, rank, count)
    if stage == "all":
        if workers == 1:
            for i in range(count):
                gluon_worker(root, i, count)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(gluon_worker, [root] * count, range(count), [count] * count))
    if stage in ("all", "merge"):
        gluon_merge(root)
