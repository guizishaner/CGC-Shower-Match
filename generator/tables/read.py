"""Validate, bind and interpolate hard-table bundles."""

import json
import math
import mpmath as mp
import numpy as np
import os
import shutil
from bisect import bisect_left, bisect_right
from itertools import product
from pathlib import Path

from generator.hard.common_fraction import Estimate
from generator.hard.models import width_parameters
from generator.hard.physical_fraction import PHYSICAL_SCHEME_ID
from generator.tables import (
    H_AXES,
    H_CELL_DTYPE,
    H_FIELDS,
    H_GEOMETRY_AXES,
    H_GEOMETRY_DTYPE,
    H_INELASTIC_DTYPE,
    H_INELASTIC_FIELD,
    H_INELASTIC_REPRESENTATION,
    H_REPRESENTATION,
    SUPPORTED_TABLE_VERSIONS,
    S_AXES,
    S_FIELDS,
    TABLE_FORMAT_VERSION,
    pair_multipliers,
    table_filename,
)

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


H_QUINTIC_INTERPOLATION = "mapped_local_quintic_v1"


def map_coordinates(axes):
    p1, p2, phi, xh = axes
    return np.log(p1), np.log(p2), 2 * np.sin(0.5 * np.asarray(phi)) ** 2, np.log(xh)


def packed_stencils(axis, coordinates, degree):
    rows = [stencil(axis, coordinate, degree) for coordinate in coordinates]
    width = max(map(len, rows))
    indices = np.zeros((len(rows), width), dtype=np.intp)
    weights = np.zeros((len(rows), width))
    for j, row in enumerate(rows):
        indices[j, :len(row)], weights[j, :len(row)] = zip(*row)
    return indices, weights


class InelasticInterpolation:
    """Use bounded local Lagrange stencils with a sign-aware interpolation amplitude."""

    def __init__(self, axes, nodes):
        mapped = map_coordinates(axes)
        self.use_mapping = tuple(np.all(np.diff(axis) > 0) for axis in mapped)
        self.mapped_axes = tuple(axis if regular else raw
                                 for axis, raw, regular in zip(mapped, axes, self.use_mapping))
        self.values = nodes[H_INELASTIC_FIELD]
        self.errors = nodes["W4_error"]

    def map(self, coordinates):
        return tuple(value if regular else raw
                     for value, raw, regular in zip(map_coordinates(coordinates), coordinates,
                                                     self.use_mapping))

    def evaluate(self, coordinates, degree=5, *, with_error=True):
        mapped = self.map(coordinates)
        stencils = [packed_stencils(axis, (coordinate,), degree)
                    for axis, coordinate in zip(self.mapped_axes, mapped)]
        value, error = self.contract(stencils, with_error=with_error)
        return float(value[0]), float(error[0]) if with_error else 0.0

    def contract(self, stencils, *, with_error):
        count = len(stencils[0][0])
        shape = (count, *(indices.shape[1] for indices, _ in stencils))
        index = []
        weights = np.ones(shape)
        for dimension, (indices, weights_axis) in enumerate(stencils):
            view = [count, 1, 1, 1, 1]
            view[dimension + 1] = indices.shape[1]
            index.append(indices.reshape(view))
            weights *= weights_axis.reshape(view)
        weights = weights.reshape(count, -1)
        index = tuple(index)
        values = self.values[index].reshape(count, -1)
        active = weights != 0
        if np.any(active & ~np.isfinite(values)):
            raise ArithmeticError("Nonfinite finite-inelastic H node")
        values = np.where(active, values, 0.0)
        same_positive = ((values > 0) | ~active).all(axis=1)
        same_negative = ((values < 0) | ~active).all(axis=1)
        same_sign = same_positive | same_negative
        amplitude = np.where(active[same_sign], abs(values[same_sign]), 1.0)
        result = np.sum(weights * values, axis=1)
        with np.errstate(over="ignore"):
            result[same_sign] = np.where(same_positive[same_sign], 1.0, -1.0) * np.exp(
                np.sum(weights[same_sign] * np.log(amplitude), axis=1)
            )
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite finite-inelastic H interpolation")
        if not with_error:
            return result, None

        errors = self.errors[index].reshape(count, -1)
        if np.any(active & (~np.isfinite(errors) | (errors < 0))):
            raise ArithmeticError("Invalid finite-inelastic H node error")
        absolute_weights = abs(weights) * np.where(active, errors, 0.0)
        uncertainty = np.sum(absolute_weights, axis=1)
        uncertainty[same_sign] = abs(result[same_sign]) * np.sum(
            absolute_weights[same_sign] / amplitude, axis=1
        )
        if not np.isfinite(uncertainty).all():
            raise ArithmeticError("Nonfinite propagated H node error")
        return result, uncertainty

    def cell_centers(self, axes):
        """Interpolate all midpoint values in bounded batches with shared axis stencils."""
        mapped = self.map(axes)
        stencils = [packed_stencils(axis, coordinates, 5)
                    for axis, coordinates in zip(self.mapped_axes, mapped)]
        shape = tuple(map(len, axes))
        output = np.empty(math.prod(shape))
        for start in range(0, len(output), 256):
            batch = slice(start, start + 256)
            rows = np.unravel_index(np.arange(start, min(batch.stop, len(output))), shape)
            window = [(indices[row], weights[row]) for (indices, weights), row in zip(stencils, rows)]
            output[batch], _ = self.contract(window, with_error=False)
        return output.reshape(shape)


def hard_coupling_provenance(stored, config):
    """Compare legacy tables on their hard-scale domain using the validated PYTHIA coupling."""
    selected = config["inputs"]["alpha_s"]
    validated = dict(provider="pythia", alpha_mz=0.118, order=2, nfmax=5, cmw=False,
                     alpha_max=0.7)
    if (selected == validated and config["hard"]["mu_min_GeV"] >= 1.0
            and stored.get("alpha_max") == -1.0
            and stored.get("infrared") == "native AlphaStrong guard"
            and stored.get("implementation") == "PYTHIA AlphaStrong"
            and stored.get("threshold_masses_GeV") == [1.5, 4.8, 171.0]
            and stored.get("renorm_scale_multiplier") == 1.0
            and stored.get("renorm_shift") == 0.0
            and all(stored.get(k) == v for k, v in selected.items() if k != "alpha_max")):
        # On this domain the uncapped coupling peaks at 0.530406. Neither the
        # upper bound nor the stored hard values changes at the cap transition.
        return dict(stored, alpha_max=0.7, infrared="native AlphaStrong cap at 0.7")
    return stored


def hard_pdf_matches(stored, active, config):
    expected = dict(stored, coupling=hard_coupling_provenance(stored["coupling"], config))
    return expected == active


def hard_manifest(metadata):
    """Select the hard inputs, including when reading a historical mixed bundle."""
    result = {k: v for k, v in metadata.items() if not k.startswith("ww_")}
    for section in ("grid", "axis_order"):
        result[section] = {k: v for k, v in metadata[section].items() if k != "WW"}
    return result


def read_bundle(directory, config):
    directory = Path(directory).resolve()
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"No table manifest in {directory}. Supply an existing build-tables output.")
    metadata = hard_manifest(json.loads(manifest.read_text(encoding="utf-8")))
    version = metadata.get("format_version")
    if version not in SUPPORTED_TABLE_VERSIONS:
        raise ValueError("Unsupported hard table format")
    inputs = config["inputs"]
    kinds = ("S", "H")
    table_hard = metadata["hard"]
    run_hard = config["hard"]
    if config["target"]["model"] == "MGBW":
        # A change of DPS reference is a local analytic shift in H.
        # The hard lookup still checks all other table inputs exactly.
        run_hard = dict(run_hard, mu0_GeV=table_hard["mu0_GeV"])
    expected = {"hard": run_hard}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Table {key} differs from the requested run")
    for key in ("working_digits", "decimal_digits", "event_relative", "tensor_orders"):
        if metadata["numerics"][key] != config["numerics"][key]:
            raise ValueError(f"Table hard numerical setting {key} differs from the requested run")
    # The area multiplies the event weight after lookup; it is absent from the tabulated kernels.
    table_target = {k: v for k, v in metadata["target"].items() if k != "S_perp_mb"}
    run_target = {k: v for k, v in config["target"].items() if k != "S_perp_mb"}
    table_target["gbw"] = width_parameters(table_target["gbw"])
    if table_target != run_target:
        raise ValueError("The table dipole model or target parameters differ from the requested run")
    pdf = metadata["pdf"]
    for key, wanted in (("set", inputs["pdf_set"]), ("member", inputs["pdf_member"]),
                        ("hard_force_positive", inputs["hard_force_positive"])):
        if pdf.get(key) != wanted:
            raise ValueError(f"Table PDF {key} differs from the requested run")
    coupling = hard_coupling_provenance(pdf["coupling"], config)
    if any(coupling.get(key) != value for key, value in inputs["alpha_s"].items()):
        raise ValueError("Table hard coupling differs from the requested run")
    if set(config["sampling"]["flavors"]) - set(metadata["grid"]["flavors"]):
        raise ValueError("The table bundle omits a requested hard flavour")
    for kind in kinds:
        path = directory / table_filename(kind, version)
        if not path.is_file():
            raise FileNotFoundError(path)
        if version >= 2:
            path = directory / table_filename(kind, version, cells=True)
            if not path.is_file():
                raise FileNotFoundError(path)
    for name in panel_files(metadata):
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(path)
    return metadata


def link_or_copy(source, destination):
    """Link an immutable input when possible, or copy it across filesystems."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def bind_inputs(source, destination):
    """Pin the hard coefficient files and their manifest for every run worker."""
    metadata = hard_manifest(json.loads((source / "manifest.json").read_bytes()))
    version = metadata["format_version"]
    names = list(panel_files(metadata))
    for kind in ("S", "H"):
        names.append(table_filename(kind, version))
        if version >= 2:
            names.append(table_filename(kind, version, cells=True))
    for name in names:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    destination.mkdir()
    for name in names:
        link_or_copy(source / name, destination / name)
    (destination / "manifest.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


class TableCoverageError(ValueError):
    """A finite physical point is outside the interpolation mesh."""


class TablePrecisionError(ArithmeticError):
    """The interpolation error calls for a direct finite evaluation."""


def brackets(axis, value, label):
    """Locate a bounded linear-interpolation interval, including its endpoints."""
    i = bisect_left(axis, value)
    for j in (i, i - 1):
        if 0 <= j < len(axis) and abs(value - axis[j]) <= 4 * math.ulp(axis[j]):
            return ((j, 1.0),)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {label} coordinate")
    if i == 0 or i == len(axis):
        raise TableCoverageError(f"{label}={value} outside table [{axis[0]}, {axis[-1]}]")
    t = (value - axis[i - 1]) / (axis[i] - axis[i - 1])
    return ((i - 1, 1.0 - t), (i, t))


class FourPointTable:
    """Read a finite W4 grid with interpolation-specific error estimates."""

    def __init__(self, directory, manifest):
        version = manifest["format_version"]
        if version == TABLE_FORMAT_VERSION:
            self.value_field = H_INELASTIC_FIELD
            dtype = H_INELASTIC_DTYPE
            representation = H_INELASTIC_REPRESENTATION
        else:
            self.value_field = "W4"
            dtype = H_GEOMETRY_DTYPE
            representation = H_REPRESENTATION
        if (manifest.get("H_representation") != representation
                or manifest.get("H_geometry_axes") != list(H_GEOMETRY_AXES)):
            raise ValueError("Unrecognized H geometry representation or axis order")
        self.axes = [np.asarray(manifest["grid"]["H"][name], dtype=float) for name in H_GEOMETRY_AXES]
        shape = tuple(map(len, self.axes))
        nodes_file = table_filename("H", version)
        cells_file = table_filename("H", version, cells=True)
        self.nodes = np.load(directory / nodes_file, mmap_mode="r", allow_pickle=False)
        self.cells = np.load(directory / cells_file, mmap_mode="r", allow_pickle=False)
        if self.nodes.shape != shape or self.nodes.dtype != np.dtype(dtype):
            raise ValueError(f"Invalid {nodes_file} geometry shape or fields")
        if (self.cells.shape != tuple(max(1, n - 1) for n in shape)
                or self.cells.dtype != np.dtype(H_CELL_DTYPE)):
            raise ValueError(f"Invalid {cells_file} geometry shape or fields")
        self.quintic = InelasticInterpolation(self.axes, self.nodes) if version == TABLE_FORMAT_VERSION else None
        self.checked_centers = frozenset()
        method = manifest.get("H_cell_interpolation")
        if method is not None:
            if self.quintic is None or method != H_QUINTIC_INTERPOLATION:
                raise ValueError("Unrecognized H cell interpolation diagnostics")
            checked = manifest.get("H_checked_centers")
            if checked is None:
                self.checked_centers = None
            else:
                for cell in checked:
                    if len(cell) != len(shape) or any(type(i) is not int or not 0 <= i < n
                                                      for i, n in zip(cell, self.cells.shape)):
                        raise ValueError("Invalid checked H midpoint index")
                self.checked_centers = frozenset(map(tuple, checked))

    def linear_value(self, ranges):
        values, errors = [], []
        for corner in product(*ranges):
            weight = math.prod(w for _, w in corner)
            node = self.nodes[tuple(i for i, _ in corner)]
            w4, error = float(node[self.value_field]), float(node["W4_error"])
            if not math.isfinite(w4) or not math.isfinite(error) or error < 0:
                raise ArithmeticError("Invalid finite four-point node or quadrature error")
            values.append(weight * w4)
            errors.append(weight * error)
        return math.fsum(values), math.fsum(errors)

    def midpoint_error(self, cell):
        residual, error = map(float, self.cells[cell])
        if not all(math.isfinite(v) and v >= 0 for v in (residual, error)):
            raise ArithmeticError(f"Invalid four-point midpoint diagnostics at {cell}")
        return residual, error

    def interpolate(self, query_ranges, coords=None):
        dimensions = [H_AXES.index(name) for name in H_GEOMETRY_AXES]
        ranges = [query_ranges[i] for i in dimensions]
        if all(len(span) == 1 for span in ranges):
            value, error = self.linear_value(ranges)
            return {self.value_field: value, "W4_error": error}, 0.0
        cell = tuple(min(span[0][0], n - 1) for span, n in zip(ranges, self.cells.shape))
        if self.quintic is None:
            value, error = self.linear_value(ranges)
            residual, center_error = self.midpoint_error(cell)
            return {self.value_field: value, "W4_error": error + center_error}, residual

        point = tuple(math.fsum(w * axis[j] for j, w in span) if coords is None or len(span) == 1
                      else coords[i] for i, span, axis in zip(dimensions, ranges, self.axes))
        value, error = self.quintic.evaluate(point)
        cubic, _ = self.quintic.evaluate(point, degree=3, with_error=False)
        residual = abs(value - cubic)
        if residual == 0.0:
            residual = abs(value - self.linear_value(ranges)[0])
        if self.checked_centers is None or cell in self.checked_centers:
            midpoint, center_error = self.midpoint_error(cell)
            residual = max(residual, midpoint)
            error += center_error
        return {self.value_field: value, "W4_error": error}, residual


class HardTables:
    scheme = PHYSICAL_SCHEME_ID

    def __init__(self, directory, cfg, *, pdf_by_flavour=None):
        self.directory = Path(directory)
        manifest = json.loads((self.directory / "manifest.json").read_bytes())
        self.version = manifest["format_version"]
        if self.version not in SUPPORTED_TABLE_VERSIONS:
            raise ValueError(f"Unsupported hard table version {self.version}")
        self.config = cfg
        self.table_config = dict(cfg, hard=manifest["hard"])
        self.h_kernel_recipe = manifest.get("H_quadrature", {}).get("kernel_recipe_sha256")
        self.s_xp_max = cfg["run"].get("s_coefficient_xp_max")
        self.pdf_by_flavour = {} if pdf_by_flavour is None else pdf_by_flavour
        self.evaluators = {}
        self.gluon_projectors = {}
        self.four_point = None
        self.pdf_provenance = manifest.get("pdf")
        self.flavors = manifest["grid"]["flavors"]
        self.digits = cfg["numerics"]["working_digits"]
        with mp.workdps(self.digits):
            self.s = mp.mpf(str(cfg["collision"]["sqrt_s_GeV"])) ** 2
            self.x_start = mp.mpf(str(cfg["target"]["gbw"]["x_start"]))
        self.cutoff = cfg["hard"]["Lambda_GeV"]
        self.relative = cfg["numerics"]["event_relative"]
        self.single_lookup = None
        self.axes, self.names, self.nodes, self.cells = {}, {}, {}, {}
        for kind in ("S", "H"):
            names = S_AXES if kind == "S" else H_AXES
            if manifest["axis_order"][kind] != ["flavors", *names]:
                raise ValueError(f"Unexpected {kind} axis order")
            axes = [manifest["grid"][kind][key] for key in names]
            for name, axis in zip(names, axes):
                if not axis or not all(math.isfinite(v) for v in axis) or any(
                    a >= b for a, b in zip(axis, axis[1:])
                ):
                    raise ValueError(f"Invalid {kind}.{name} axis")
            self.axes[kind], self.names[kind] = axes, names
            if self.version >= 3 and kind == "H":
                self.geometry = FourPointTable(self.directory, manifest)
                continue
            shape = (len(self.flavors), *(len(axis) for axis in axes))
            nodes_file = table_filename(kind, self.version)
            data = np.load(self.directory / nodes_file, mmap_mode="r", allow_pickle=False)
            if kind == "S":
                required = (*S_FIELDS, "Nq_error", "Ng_error")
            else:
                required = ("H", "H_error", "complete_H_gate")
            if kind == "H" and self.version == 2:
                required += (*H_FIELDS, "defined")
            if data.shape != shape or not set(required).issubset(data.dtype.names or ()):
                raise ValueError(f"Invalid {nodes_file} shape or fields")
            self.nodes[kind] = data
            if self.version >= 2:
                cells_file = table_filename(kind, self.version, cells=True)
                residuals = np.load(
                    self.directory / cells_file, mmap_mode="r", allow_pickle=False
                )
                cell_shape = (len(self.flavors), *(max(1, n - 1) for n in shape[1:]))
                fields = S_FIELDS if kind == "S" else H_FIELDS
                if residuals.shape != cell_shape or residuals.dtype.names != fields:
                    raise ValueError(f"Invalid {cells_file} shape or fields")
                self.cells[kind] = residuals
        for filename in panel_files(manifest):
            axes = [np.asarray(axis) for axis in self.axes["S"]]
            panels = read_panels(self.directory / filename, axis_map(*axes), self.flavors)
            self.single_lookup = SingleLookup(axes, self.flavors, self.nodes["S"], panels)

    def coordinates(self, draw):
        """Apply the physical X support before asking the table for any coefficient."""
        p = draw["point"]
        with mp.workdps(self.digits):
            if draw["category"] == "B":
                x = mp.mpf(p["x"])
                pt2 = mp.fsum(mp.mpf(v) ** 2 for v in p["p"])
                X = pt2 / (x * self.s)
                # Preserve the open physical interval when converting to binary64.
                xp = min(float(x), math.nextafter(1.0, 0.0))
                coords = (float(mp.sqrt(pt2)), xp, float(X))
                kind = "S"
            elif draw["category"] == "H":
                x1, x2 = mp.mpf(p["x1"]), mp.mpf(p["x2"])
                x = x1 + x2
                a, b = map(mp.mpf, p["p1"])
                c, d = map(mp.mpf, p["p2"])
                p12, p22 = a*a + b*b, c*c + d*d
                X = (p12 / x1 + p22 / x2) / self.s
                angle = math.atan2(float(abs(a*d - b*c)), float(a*c + b*d))
                coords = (
                    float(mp.sqrt(p12)), float(mp.sqrt(p22)), float(x1 / x),
                    angle, float(X), float(x),
                )
                kind = "H"
            else:
                raise ValueError(f"Unknown hard category {draw['category']}")
            if not (0 < x < 1 and 0 < X <= self.x_start):
                coords = None
        return kind, X, coords

    def evaluate(self, draw):
        kind, X, coords = self.coordinates(draw)
        if coords is None:
            return X, None
        flavour = draw["pdg"]
        try:
            value = self.lookup(kind, flavour, coords)
        except (TableCoverageError, TablePrecisionError):
            value = self.direct(kind, flavour, coords)
        return X, self.apply_dps_scale(flavour, coords, value) if kind == "H" else value

    def direct(self, kind, flavour, coords):
        """Use the table's own coefficient definitions at the exact physical point."""
        evaluator = self.coefficient_evaluator(flavour)
        if kind == "S":
            pt, xp, xb = coords
            if self.s_xp_max is not None:
                xp = min(xp, self.s_xp_max)
            values = evaluator.single(pt, xp, xb)
            return dict(Born=mp.mpf(values["Born"]), Born_error=mp.mpf(0),
                        Nq=Estimate(mp.mpf(values["Nq"]), mp.mpf(values["Nq_error"])),
                        Ng=Estimate(mp.mpf(values["Ng"]), mp.mpf(values["Ng_error"])))
        if self.four_point is None:
            if self.h_kernel_recipe is None:
                from generator.kernels.four_point import AdaptiveFourPoint

                self.four_point = AdaptiveFourPoint(self.table_config)
            else:
                from generator.kernels.four_point import HighFourPoint
                from generator.kernels.four_point import kernel_recipe

                if kernel_recipe() != self.h_kernel_recipe:
                    raise ValueError("The H direct evaluator requires the coordinate recipe used by the table")
                self.four_point = HighFourPoint(self.table_config)
        p, q, _, phi, xh, _ = coords
        entry = self.four_point.evaluate((p, q, phi, xh))
        values = evaluator.assemble_pair(*coords, four={H_INELASTIC_FIELD: entry.value,
                                                       "W4_error": entry.error})
        return Estimate(mp.mpf(values["H"]), mp.mpf(values["H_error"]))

    def gluon_projection(self, flavour):
        from generator.kernels.build import load as gluon_load
        from generator.hard.coefficients import HardGluonProjection

        if flavour not in self.gluon_projectors:
            pdf = self.coefficient_evaluator(flavour).pdf
            self.gluon_projectors[flavour] = HardGluonProjection(self.config, gluon_load(), pdf)
        return self.gluon_projectors[flavour]

    def check_draw(self, draw):
        """Check physical support and grid coverage before starting a production worker."""
        kind, _, coords = self.coordinates(draw)
        if coords is not None:
            try:
                if draw["pdg"] not in self.flavors:
                    raise ValueError(f"Missing quark flavour {draw['pdg']}")
                self.ranges(kind, coords)
            except ValueError as exc:
                raise ValueError(f"Hard draw {draw['key']}: {exc}") from exc

    def ranges(self, kind, coords):
        if len(coords) != len(self.names[kind]):
            raise ValueError(f"{kind} requires {len(self.names[kind])} coordinates")
        if kind == "S":
            pt, xp, xb = coords
            if not 0 < xp < 1:
                raise ValueError("The physical projectile fraction must be in (0, 1)")
            query_xp = min(xp, self.s_xp_max) if self.s_xp_max is not None else xp
            coords = (pt, float(query_xp), xb)
        if kind == "H":
            p1, p2, z, phi = coords[:4]
            if phi == 0 and z == p1 / (p1 + p2):
                raise ValueError("The exactly collinear H coefficient has no pointwise value")
        ranges = [
            brackets(axis, v, f"{kind}.{name}")
            for axis, v, name in zip(self.axes[kind], coords, self.names[kind])
        ]
        exact = all(len(r) == 1 for r in ranges)
        if not exact and self.version == 1:
            raise ValueError(f"{kind} off-grid values require midpoint checks. Build a version 2 table.")
        return ranges, exact

    def lookup(self, kind, flavor, coords):
        ranges, exact = self.ranges(kind, coords)
        row = self.flavors.index(flavor)
        if kind == "S" and self.single_lookup is not None:
            p, xp, xb = coords
            x = min(xp, self.s_xp_max) if self.s_xp_max is not None else xp
            values, errors = self.single_lookup(flavor, (p, x, xb))
            born, nq, ng = map(float, values)
            born_error, nq_error, ng_error = map(float, errors)
            for name, value, error in zip(S_FIELDS, values, errors):
                self.check_error(name, value, error)
            return dict(Born=mp.mpf(born), Born_error=mp.mpf(born_error),
                        Nq=Estimate(mp.mpf(nq), mp.mpf(nq_error)), Ng=Estimate(mp.mpf(ng), mp.mpf(ng_error)))
        if kind == "H" and self.version >= 3:
            return self.geometry_coefficient(flavor, coords, ranges)
        nodes = self.nodes[kind]
        fields = S_FIELDS if kind == "S" else H_FIELDS
        errors = dict.fromkeys(fields, 0.0)
        if exact:
            node = nodes[(row, *(r[0][0] for r in ranges))]

            def at(name):
                return float(node[name])

        else:
            cell_index = tuple(
                min(r[0][0], max(0, len(a) - 2)) for a, r in zip(self.axes[kind], ranges)
            )
            residuals = self.cells[kind][(row, *cell_index)]
            errors = {field: float(residuals[field]) for field in fields}
            if any(not math.isfinite(e) or e < 0 for e in errors.values()):
                raise ArithmeticError(f"Invalid {kind} midpoint residual at {cell_index}")
            corners = [
                (math.prod(w for _, w in c), nodes[(row, *(i for i, _ in c))])
                for c in product(*ranges)
            ]

            def at(name):
                return math.fsum(w * float(rec[name]) for w, rec in corners)

        if kind == "S":
            result = {"Born": mp.mpf(at("Born")), "Born_error": mp.mpf(errors["Born"])}
            self.check_error("Born", at("Born"), errors["Born"])
            for name in ("Nq", "Ng"):
                value = Estimate(mp.mpf(at(name)), mp.mpf(at(name + "_error") + errors[name]))
                self.check_error(name, value.value, value.error)
                result[name] = value
            return result
        if self.version == 1:
            value, interpolation = at("H"), 0.0
        else:
            factors = pair_multipliers(*coords[:4], self.cutoff)
            value = math.fsum(w * at(name) for w, name in zip(factors, fields))
            interpolation = math.fsum(abs(w) * errors[name] for w, name in zip(factors, fields))
            self.check_error("H interpolation", value, interpolation)
        estimate = Estimate(mp.mpf(value), mp.mpf(at("H_error") + interpolation))
        return estimate

    def geometry_coefficient(self, flavor, coords, ranges):
        evaluator = self.coefficient_evaluator(flavor)
        four, residual = self.geometry.interpolate(ranges, coords)
        result = evaluator.assemble_pair(*coords, four=four, residual=residual)
        self.check_error("H interpolation", result["H"], result["H_interpolation_error"])
        return Estimate(mp.mpf(result["H"]), mp.mpf(result["H_error"]))

    def coefficient_evaluator(self, flavor):
        from generator.hard.coefficients import HardTableCoefficients

        if flavor not in self.evaluators:
            evaluator = HardTableCoefficients(self.table_config, flavor, pdf=self.pdf_by_flavour.get(flavor))
            provenance = {k: v for k, v in evaluator.pdf.provenance.items() if k != "quark_pdg"}
            if not hard_pdf_matches(self.pdf_provenance, provenance, self.config):
                raise ValueError("Active PDF or coupling differs from the installed hard table")
            self.evaluators[flavor] = evaluator
            self.pdf_by_flavour[flavor] = evaluator.pdf
        return self.evaluators[flavor]

    def apply_dps_scale(self, flavor, coords, estimate):
        before = self.table_config["hard"]["mu0_GeV"]
        after = self.config["hard"]["mu0_GeV"]
        if before == after:
            return estimate
        evaluator = self.coefficient_evaluator(flavor)
        with mp.workdps(self.digits):
            shift = evaluator.dps_shift(*coords, mu0_table=before, mu0_run=after)
            return Estimate(estimate.value + shift, estimate.error)

    def check_error(self, name, value, error):
        if not math.isfinite(value) or not 0 <= error <= self.relative * abs(value):
            raise TablePrecisionError(
                f"{name}={value} with estimated error {error} exceeds the hard-table "
                "precision target. Refine the contributing cell."
            )
