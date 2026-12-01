"""Generate the MGBW four-point harmonics from the coordinate-space kernel."""

from concurrent.futures import ProcessPoolExecutor
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import k1e

from .k1_four_point import ANGLE_INTERVALS
from .k1_inclusive import panels


SOURCE = Path(__file__).resolve().parents[2]
RECIPE = SOURCE / "configs/mgbw_coordinate_grid.json"
LEVELS = ("coarse", "fine", "refined")


def directory():
    return Path(os.environ.get("GBW_KERNEL_CACHE", SOURCE / "results/cache/mgbw")).resolve()


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class CoordinateIntegral:
    """Evaluate the finite coordinate integrand and its cosine coefficients."""

    def __init__(self, library, degree, theta_count, split_scale):
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        count = np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS")
        self.library = ct.CDLL(os.fspath(library))
        self.evaluate = self.library.evaluate_coordinate
        self.evaluate.restype = ct.c_int
        self.evaluate.argtypes = [
            pointer, ct.c_int, pointer, pointer, ct.c_int, pointer, pointer, ct.c_int,
            pointer, pointer, ct.c_int, ct.c_double, ct.c_double, pointer, count,
        ]
        self.gamma_axis = np.linspace(math.log(1e-7), math.log(1e4), 6145)
        radius = np.exp(self.gamma_axis)
        gamma = radius - np.log(radius * k1e(radius))
        self.gamma_coeff = np.ascontiguousarray(CubicSpline(self.gamma_axis, gamma).c.T)
        self.split_scale = split_scale
        self.degree = degree
        theta, weight = panels(ANGLE_INTERVALS, theta_count // (len(ANGLE_INTERVALS) - 1))
        if len(theta) != theta_count:
            raise ValueError("Use a complete outer angular rule")
        self.cos_theta, self.sin_theta = np.cos(theta), np.sin(theta)
        cosines = np.cos(theta[:, None] * np.arange(degree + 1))
        self.projection = weight[:, None] * cosines / math.pi
        self.unmix = np.linalg.solve(cosines.T @ self.projection, np.eye(degree + 1))

    @staticmethod
    @lru_cache(maxsize=12)
    def rule(order):
        return np.polynomial.legendre.leggauss(order)

    def points(self, geometry, orders):
        x, wx = self.rule(orders[0])
        y, wy = self.rule(orders[1])
        geometry = np.ascontiguousarray(geometry, dtype=np.float64)
        values = np.empty(len(geometry))
        work = np.zeros(len(geometry), dtype=np.uint64)
        failed = self.evaluate(
            geometry, len(geometry), x, wx, len(x), y, wy, len(y), self.gamma_axis, self.gamma_coeff,
            len(self.gamma_axis) - 1, 1 / (self.gamma_axis[1] - self.gamma_axis[0]),
            self.split_scale, values, work,
        )
        if failed or not np.isfinite(values).all():
            raise ArithmeticError(f"Coordinate quadrature failed at {geometry[failed-1]}")
        return values

    def modes(self, d, r, orders, *, orthogonal):
        r = np.asarray(r)
        result = np.zeros((len(r), self.degree + 1))
        if d == 0:
            result[:, 0] = self.points(np.column_stack((r, r, r * 0)), orders)
            return result
        zero = r == 0
        if zero.any():
            result[zero, 0] = self.points([(d, 0, 0)], orders)[0]
        rr = r[~zero, None]
        if rr.size:
            w = np.hypot(d + rr * self.cos_theta, rr * self.sin_theta)
            angle = np.arctan2(d * self.sin_theta, rr + d * self.cos_theta)
            geometry = np.column_stack((w.ravel(), np.broadcast_to(rr, w.shape).ravel(), angle.ravel()))
            raw = self.points(geometry, orders).reshape(w.shape) @ self.projection
            if orthogonal:
                raw = raw @ self.unmix
                raw[:, 1:] *= .5
            result[~zero] = raw
        return result


def prepare(dest, spec, shards):
    """Initialize a shareable build and compile its standalone quadrature library."""
    if shards < 1:
        raise ValueError("The number of coordinate shards must be positive")
    work = dest / "coordinate_work"
    work.mkdir(parents=True, exist_ok=True)
    cpp = SOURCE / "event_evolution/src/mgbw_coordinate.cpp"
    header = SOURCE / "event_evolution/include/mgbw_coordinate_kernel.hpp"
    plan = dict(recipe=json.loads(Path(spec).read_bytes()), shards=shards,
                implementation=sha256(cpp.read_bytes() + header.read_bytes() + Path(__file__).read_bytes()).hexdigest())
    path = work / "plan.json"
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError("Resume the coordinate build with the same source, grid and shard count")
    lib = work / "coordinate.so"
    if not lib.is_file():
        pending = work / "coordinate.pending.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-fPIC", "-shared",
                        "-I", str(header.parent), str(cpp), "-o", str(pending)], check=True)
        pending.replace(lib)
    if not path.exists():
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(plan, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)
    return work, plan


def worker(dest, rank):
    """Evaluate the disjoint displacement rows assigned to one worker."""
    work = dest / "coordinate_work"
    plan = json.loads((work / "plan.json").read_bytes())
    library = work / "coordinate.so"
    if not 0 <= rank < plan["shards"]:
        raise ValueError("The coordinate worker rank is outside its plan")
    for name in LEVELS:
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


def merge(dest):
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


def build(dest, *, spec=RECIPE, stage="all", shards=1, rank=None, workers=1):
    dest = Path(dest).resolve()
    if stage in ("all", "prepare"):
        prepare(dest, spec, shards)
    if stage == "worker":
        worker(dest, rank)
    if stage == "all":
        if workers == 1:
            for i in range(shards):
                worker(dest, i)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                list(pool.map(worker, [dest] * shards, range(shards)))
    if stage in ("all", "merge"):
        merge(dest)
    return dest
