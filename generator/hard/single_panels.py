"""Build cell-local Born, Nq and Ng interpolants from the hard coefficients."""

from functools import lru_cache
import itertools
import math

import numpy as np
from scipy.special import expit

from .single_interpolation import ERROR_FIELDS, PANEL_FILE, axis_map, load_panel_arrays, polynomial
from .table_coefficients import HardTableCoefficients
from .table_geometry import S_AXES, S_FIELDS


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
