"""Evaluate disjoint hard grid ranges and assemble their midpoint residuals."""

from collections import Counter
import itertools
import math
import os

import numpy as np

from .config import validate
from .hard.h_interpolation import InelasticInterpolation
from .hard.k1_accuracy import AdaptiveFourPoint
from .hard.table_coefficients import HardTableCoefficients
from .hard.table_geometry import (
    H_CELL_DTYPE, H_GEOMETRY_AXES, H_INELASTIC_DTYPE, H_INELASTIC_FIELD, S_AXES,
    S_FIELDS, table_filename,
)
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
    from .hard.h_projection import CONVERGENCE, CUTS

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
    validate(config)
    os.environ["GBW_COUPLING_LIBRARY"] = str(build / "lib" / "libgbw_coupling.so")
    flavors = grid["flavors"] if "S" in kinds else grid["flavors"][:1]
    evaluators = [HardTableCoefficients(config, pdg) for pdg in flavors]
    four_point = None
    if "H" in kinds:
        if high_h:
            from .hard.h_projection import HighFourPoint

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
