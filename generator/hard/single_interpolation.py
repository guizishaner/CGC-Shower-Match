"""Read the signed inclusive coefficients and their local interpolation estimates."""

from bisect import bisect_left, bisect_right
import math

import numpy as np

from .table_geometry import S_FIELDS

ERROR_FIELDS = (None, "Nq_error", "Ng_error")
PANEL_FILE = "single_inclusive_panels.npz"
SCHEME = "mapped_cubic_with_local_panels_v1"


def axis_map(p, x, xb):
    return np.log(p), np.log(x) - np.log1p(-x), np.log(xb)


def panel_files(metadata):
    scheme = metadata.get("S_interpolation")
    if scheme is None:
        return ()
    if scheme != SCHEME:
        raise ValueError(f"Unsupported S interpolation scheme {scheme!r}")
    return (PANEL_FILE,)


def polynomial(axis, point, indices):
    coords = [axis[i] for i in indices]
    return [(i, math.prod((point - xj) / (xi - xj) for j, xj in enumerate(coords) if k != j))
            for k, (i, xi) in enumerate(zip(indices, coords))]


def stencil(axis, point, degree):
    n = len(axis)
    upper = bisect_left(axis, point)
    for i in (upper, upper - 1):
        if 0 <= i < n and point == axis[i]:
            return [(i, 1.0)]
    if not 0 < upper < n:
        raise ValueError("S coefficient query lies outside its mapped grid")
    lower = upper - 1
    span = axis[lower + 1] - axis[lower]
    left = bisect_right(axis, axis[lower] - 0.45 * span) - 1
    right = bisect_left(axis, axis[lower + 1] + 0.45 * span)
    if degree == 5 and n >= 6:
        for offset in (-2, -3, -1, -4, 0):
            start = min(max(0, lower + offset), n - 6)
            weights = polynomial(axis, point, range(start, start + 6))
            if math.fsum(abs(w) for _, w in weights) <= 3.0:
                return weights
    if n >= 4:
        start = min(max(0, lower - 1), n - 4)
        options = [range(start, start + 4)]
        if left >= 0 and right < n:
            options.append((left, lower, lower + 1, right))
        for offset in (-2, 0):
            start = min(max(0, lower + offset), n - 4)
            options.append(range(start, start + 4))
        for indices in options:
            weights = polynomial(axis, point, indices)
            if math.fsum(abs(w) for _, w in weights) <= 3.0:
                return weights
    return polynomial(axis, point, (lower, lower + 1))


def local_interval(axis, value):
    return int(np.clip(np.searchsorted(axis, value, side="right") - 1, 0, len(axis) - 2))


def load_panel_arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        cells = archive["cells"]
        orders = archive["orders"]
        values = archive["values"]
        errors = archive["errors"]
        residuals = archive["residuals"]
    n = len(orders)
    shape = (n, 6, 6, 6, 3)
    if (cells.shape != (n, 4) or orders.shape != (n,) or cells.dtype.kind not in "iu"
            or orders.dtype.kind not in "iu" or not np.isin(orders, (4, 6)).all()
            or values.shape != shape or errors.shape != shape or residuals.shape != (n, 3)
            or not all(np.isfinite(a).all() for a in (values, errors, residuals))
            or np.any(errors < 0) or np.any(residuals < 0)):
        raise ValueError("Malformed single-parton interpolation panels")
    return cells, orders, values, errors, residuals


def read_panels(path, mapped, flavors):
    """Read the optional cell-local coefficient polynomials."""
    cells, orders, values, errors, residuals = load_panel_arrays(path)
    panels = {}
    for i, (pdg, *cell) in enumerate(cells.tolist()):
        key = (pdg, *cell)
        if (pdg not in flavors or key in panels
                or any(not 0 <= j < len(axis) - 1 for axis, j in zip(mapped, cell))):
            raise ValueError(f"Invalid or duplicate S interpolation panel {key}")
        n = int(orders[i])
        panel_axes = [np.linspace(axis[j], axis[j + 1], n) for axis, j in zip(mapped, cell)]
        panels[key] = panel_axes, values[i, :n, :n, :n], errors[i, :n, :n, :n], residuals[i]
    return panels


class SingleLookup:
    def __init__(self, axes, flavors, nodes, panels):
        self.axes = tuple(np.asarray(axis) for axis in axes)
        self.mapped = axis_map(*self.axes)
        self.flavors = flavors
        self.nodes = nodes
        self.panels = panels

    def regular(self, row, mapped, degree):
        stencils = [stencil(axis, coordinate, degree) for axis, coordinate in zip(self.mapped, mapped)]
        indices = [[i for i, _ in weights] for weights in stencils]
        axis_weights = [[w for _, w in weights] for weights in stencils]
        weights = np.multiply.reduce(np.broadcast_arrays(*np.ix_(*axis_weights)))
        values = self.nodes[row][np.ix_(*indices)]
        prediction = np.array([np.sum(weights * values[name]) for name in S_FIELDS])
        error = np.array([np.sum(abs(weights) * values[name]) if name else 0 for name in ERROR_FIELDS])
        return prediction, error

    def __call__(self, pdg, coords):
        coordinates = axis_map(*coords)
        cell = (pdg, *[local_interval(axis, q) for axis, q in zip(self.axes, coords)])
        panel = self.panels.get(cell)
        if panel is None:
            row = self.flavors.index(pdg)
            value, error = self.regular(row, coordinates, 3)
            check_value, _ = self.regular(row, coordinates, 5)
            return value, error + abs(check_value - value)
        axes, values, node_errors, residual = panel
        basis = [[w for _, w in polynomial(axis, point, range(len(axis)))]
                 for axis, point in zip(axes, coordinates)]
        weights = np.multiply.reduce(np.broadcast_arrays(*np.ix_(*basis)))[..., None]
        value = np.sum(weights * values, axis=(0, 1, 2))
        error = np.sum(abs(weights) * node_errors, axis=(0, 1, 2))
        return value, error + residual
