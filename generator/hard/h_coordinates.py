"""Generate the additional, sparse four-point coordinate harmonics for the 5.36 TeV grids."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from .coordinate_cache import CoordinateIntegral, SOURCE, save_npz
from .k1_four_point import ANGLE_INTERVALS


RECIPE = SOURCE / "configs/mgbw_h_coordinate_grid.json"
CACHE_NAME = "k1_h"
SCHEME = "mgbw-sparse-harmonics-v1"
BASE = 72
MAX_MODE = 324


def axis(values):
    points = np.asarray(values, dtype=np.float64)
    if (points.ndim != 1 or len(points) < 2 or points[0] != 0
            or not np.isfinite(points).all() or np.any(np.diff(points) <= 0)):
        raise ValueError("Invalid H coordinate axis")
    return points


def support(rule, size):
    ranges = rule["ranges"]
    stops = 0
    rows = []
    for start, stop in ranges:
        if type(start) is not int or type(stop) is not int or not stops <= start < stop <= size:
            raise ValueError("Overlapping or invalid H coordinate ranges")
        rows.append(np.arange(start, stop))
        stops = stop
    if not rows:
        raise ValueError("Empty H coordinate rule")
    return np.concatenate(rows)


class CoordinatePlan:
    def __init__(self, recipe):
        self.d, self.r = axis(recipe["d"]), axis(recipe["r"])
        self.d_prior, self.r_prior = axis(recipe["d_prior"]), axis(recipe["r_prior"])
        for old, new in ((self.d_prior, self.d), (self.r_prior, self.r)):
            if old[-1] != new[-1] or not np.isin(old, new).all():
                raise ValueError("The H spacing comparison requires nested coordinate axes")
        self.split_scale = recipe["split_scale"]
        if not math.isfinite(self.split_scale) or self.split_scale <= 0:
            raise ValueError("Invalid H local subtraction scale")
        size = len(self.d) * len(self.r)
        order = tuple((*recipe["low"], *recipe["high"], recipe["extension"]))
        self.ids = tuple(support(rule, size) for rule in order)
        self.shuffled = tuple(np.random.default_rng(i).permutation(ids) for i, ids in enumerate(self.ids))
        nlow = len(recipe["low"])
        self.base_support = self.ids[:nlow]
        self.extra_support = self.ids[nlow:-1]
        self.extension = self.ids[-1]
        self.exterior = np.asarray(recipe["exterior"], dtype=np.int64)
        if len(np.unique(self.exterior)) != len(self.exterior) or not np.isin(self.exterior, self.extension).all():
            raise ValueError("Invalid exterior nodes for the high harmonic check")
        if not np.array_equal(np.sort(np.concatenate(self.base_support)), np.arange(size)):
            raise ValueError("Incomplete or overlapping low harmonic support")
        self.coverage = np.full(size, BASE, dtype=np.int16)
        for rule, indices in zip(recipe["high"], self.extra_support, strict=True):
            if self.coverage[indices].max() != BASE or not BASE < rule["modes"] < MAX_MODE:
                raise ValueError("Overlapping or invalid high harmonic support")
            self.coverage[indices] = rule["modes"]
        if recipe["extension"]["modes"] != MAX_MODE:
            raise ValueError("The H extension requires modes through 324")
        self.rules = []
        for i, rule in enumerate(order):
            degree, theta, inner = rule["modes"], rule["theta"], tuple(rule["inner"])
            if (not type(degree) is int or not BASE <= degree <= MAX_MODE
                    or not type(theta) is int or theta <= degree or theta % (len(ANGLE_INTERVALS) - 1)
                    or len(inner) != 2 or any(type(n) is not int or n <= 0 for n in inner)):
                raise ValueError("Invalid angular or inner H quadrature order")
            self.rules.append((degree, theta, inner, i >= nlow, i == len(order) - 1))

    def tasks(self, shards, rank):
        # A fixed permutation spreads the expensive near-axis knots across ranks.
        return (ids[rank::shards] for ids in self.shuffled)


def prepare(root, shards, identity):
    work = root / "h_coordinate_work"
    work.mkdir(parents=True, exist_ok=True)
    cpp = SOURCE / "event_evolution/src/mgbw_coordinate.cpp"
    header = SOURCE / "event_evolution/include/mgbw_coordinate_kernel.hpp"
    source_hash = sha256(cpp.read_bytes() + header.read_bytes()
                         + Path(__file__).read_bytes() + (SOURCE / "generator/hard/coordinate_cache.py").read_bytes())
    plan = dict(recipe=identity, shards=shards, implementation=source_hash.hexdigest())
    path = work / "plan.json"
    if path.exists() and json.loads(path.read_bytes()) != plan:
        raise ValueError("Resume the H coordinate build with the same recipe, source and rank count")
    lib = work / "coordinate.so"
    if not path.exists():
        with TemporaryDirectory(dir=work) as name:
            pending = Path(name) / "coordinate.so"
            subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-ffp-contract=off",
                            "-fPIC", "-shared", "-I", str(header.parent), str(cpp), "-o", str(pending)], check=True)
            pending.replace(lib)
            candidate = Path(name) / "plan.json"
            candidate.write_text(json.dumps(plan, allow_nan=False) + "\n", encoding="utf-8")
            candidate.replace(path)
    return work


def worker(work, plan, shards, rank):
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
        first = BASE + 1 if high else 0
        last = degree + 1 if high else BASE + 1
        result = np.empty((len(ids), last - first))
        di, ri = np.divmod(ids, len(plan.r))
        for i in np.unique(di):
            keep = di == i
            values = engines[key].modes(plan.d[i], plan.r[ri[keep]], inner, orthogonal=True)
            result[keep] = values[:, first:last]
        save_npz(target, ids=ids, values=result)
        print(f"H coordinate rank {rank} rule {group}: {len(ids)} points", flush=True)


def merge(root, work, plan, shards, identity):
    # A build product becomes visible only after all groups are assembled.
    with TemporaryDirectory(dir=root, prefix=".coordinate-h-") as scratch:
        staged = Path(scratch) / CACHE_NAME
        staged.mkdir()
        field = np.lib.format.open_memmap(staged / "coefficients.npy", mode="w+", dtype=np.float64,
                                          shape=(MAX_MODE + 1, len(plan.d)*len(plan.r)))
        field.fill(0)
        for group, (degree, _, _, high, extension) in enumerate(plan.rules):
            first = BASE + 1 if high else 0
            last = degree + 1 if high else BASE + 1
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
        projection = SOURCE / "event_evolution/src/mgbw_h_projection.cpp"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-ffp-contract=off",
                        "-fPIC", "-shared", str(projection), "-o", str(staged / "projection.so")], check=True)
        save_npz(staged / "geometry.npz", d=plan.d, r=plan.r, d_prior=plan.d_prior, r_prior=plan.r_prior,
                 split_scale=plan.split_scale, recipe=identity, exterior=plan.exterior,
                 exterior_from=plan.coverage[plan.exterior] + 1)
        staged.rename(root / CACHE_NAME)


def build(root, *, spec=RECIPE, stage="all", shards=1, rank=None, workers=1):
    raw = Path(spec).read_bytes()
    identity = sha256(raw).hexdigest()
    recipe = json.loads(raw)
    plan = CoordinatePlan(recipe)
    work = root / "h_coordinate_work"
    if (root / CACHE_NAME).exists():
        raise FileExistsError(root / CACHE_NAME)
    if stage in ("all", "prepare"):
        prepare(root, shards, identity)
    if stage in ("worker", "merge"):
        saved = json.loads((work / "plan.json").read_bytes())
        if (saved["recipe"], saved["shards"]) != (identity, shards):
            raise ValueError("H coordinate worker must use the prepared recipe and rank count")
    if stage == "worker":
        worker(work, plan, shards, rank)
    if stage == "all":
        if workers == 1:
            for i in range(shards):
                worker(work, plan, shards, i)
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(worker, work, plan, shards, i) for i in range(shards)]
                for job in jobs:
                    job.result()
    if stage in ("all", "merge"):
        merge(root, work, plan, shards, identity)
