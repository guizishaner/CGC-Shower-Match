"""Refine selected inelastic hard-table integrals."""

import json
import math
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory

from generator.config import configure, load as config_load, validate
from generator.events.phase_space import transverse_pair
from generator.hard.models import MGBW
from generator.kernels.four_point import (
    FourPoint,
    four_point_rules,
    inelastic_companion,
    inelastic_transform,
)
from generator.kernels.inclusive import fundamental
from generator.tables import (
    H_INELASTIC_DTYPE,
    H_INELASTIC_FIELD,
    H_INELASTIC_REPRESENTATION,
    TABLE_FORMAT_VERSION,
    table_filename,
)
from generator.tables.build import RELEASE, corner_mean, grid_axes, validate_axes
from generator.tables.read import (
    H_QUINTIC_INTERPOLATION,
    HardTables,
    InelasticInterpolation,
    link_or_copy,
    panel_files,
    read_bundle,
)

class InelasticRefinement:
    """Refine the coordinate integral and the finite DPS companion independently."""

    def __init__(self, config, paths):
        self.dipole = MGBW(config["target"])
        self.mu0 = config["hard"]["mu0_GeV"]
        self.paths = paths
        self.rules = []

    def rule(self, index, parent):
        if index == len(self.rules):
            path = self.paths[index]
            mesh = FourPoint.from_modes(path)
            axes = ((parent.d, mesh.d), (parent.r, mesh.r))
            if (mesh.split_scale != parent.split_scale or mesh.modes < parent.modes
                    or any(old[-1] > new[-1] or not np.isin(old, new).all() for old, new in axes)
                    or (mesh.modes == parent.modes and all(len(old) == len(new) for old, new in axes))):
                raise ValueError(f"Coordinate rule must refine the previous rule at fixed split scale: {path}")
            self.rules.append(mesh)
        return self.rules[index]

    def evaluate(self, coords, budget, retained):
        p1, p2, phi, xh = coords
        _, quark, gluon = transverse_pair(p1, p2, phi)
        p, q = np.asarray(quark), np.asarray(gluon)
        beta = self.dipole.beta(xh)
        coarse, fine = four_point_rules()
        baseline = fine
        scale = fine.split_scale
        floor = 0.0 if retained is None else retained
        if floor >= budget:
            raise ArithmeticError(f"H at {coords}: retained error {floor:.6g} exhausts {budget:.6g}")
        old, _ = inelastic_transform(p, q, beta, coarse)
        current, last_modes = inelastic_transform(p, q, beta, fine)
        coordinate_error = 2 * (abs(current - old) + last_modes)
        low, _ = inelastic_companion(p, q, beta, self.mu0, scale, 20)
        dps, tail = inelastic_companion(p, q, beta, self.mu0, scale, 32)
        momentum_error = 2 * abs(dps - low) + tail
        stage, order = 0, 32
        error = floor + coordinate_error + momentum_error
        while error > budget:
            more_coordinates = stage < len(self.paths)
            if order == 32 and (
                (more_coordinates and momentum_error > coordinate_error)
                or (not more_coordinates and floor + coordinate_error <= budget)
            ):
                high, tail = inelastic_companion(p, q, beta, self.mu0, scale, 64)
                momentum_error = 2 * abs(high - dps) + tail
                dps, order = high, 64
            elif more_coordinates:
                fine = self.rule(stage, fine)
                meshes = ((baseline.d, fine.d), (baseline.r, fine.r))
                if retained is None and any(
                    np.any(np.diff(np.searchsorted(new, old)) < 2) for old, new in meshes
                ):
                    raise ValueError(
                        f"H at {coords}: supply retained_error for the shared coordinate intervals "
                        f"of {self.paths[stage]}"
                    )
                high, last_modes = inelastic_transform(p, q, beta, fine)
                coordinate_error = 2 * (abs(high - current) + last_modes)
                current = high
                stage += 1
            else:
                raise ArithmeticError(
                    f"H at {coords}: error estimate {error:.6g} exceeds budget {budget:.6g}; "
                    f"coordinate={coordinate_error:.6g}, DPS={momentum_error:.6g}, retained={floor:.6g}"
                )
            error = floor + coordinate_error + momentum_error
        value = math.fsum((current, dps))
        if not all(math.isfinite(x) for x in (value, error)):
            raise ArithmeticError(f"Nonfinite H at {coords}")
        return value, error, stage, order


def requests(entries, shape):
    """Parse integer grid indices and absolute errors in the tabulated units."""
    points = {}
    for row in entries:
        index = tuple(row["index"])
        budget, retained = row["budget"], row.get("retained_error")
        if (len(index) != len(shape)
                or any(type(i) is not int or not 0 <= i < n for i, n in zip(index, shape))
                or index in points or not math.isfinite(budget) or budget <= 0
                or (retained is not None and (not math.isfinite(retained) or retained < 0))):
            raise ValueError(f"Invalid or duplicate H refinement point: {row}")
        points[index] = budget, retained
    return points


def elastic_grid(axes, dipole):
    p1, p2, phi, xh = np.ix_(*axes)
    beta = np.array([dipole.beta(float(x)) for x in xh.ravel()])
    ky = p2 * np.where(phi == math.pi, 0, np.sin(phi))
    kt2 = (p1 + p2 * np.cos(phi)) ** 2 + ky**2
    return fundamental(kt2, beta) * (p1 / (p1**2 + beta))**2


def refine_h(config_path, source, plan_path, output, *, q0_sq=None):
    config = config_load(config_path)
    configure(config)
    if q0_sq is not None:
        config["target"]["gbw"]["Q0_sq_GeV2"] = q0_sq
        validate(config)
    source, dest = Path(source).resolve(), Path(output).resolve()
    table_root = RELEASE / "results" / "tables"
    if dest == RELEASE or (RELEASE in dest.parents and table_root not in dest.parents):
        raise ValueError("Use results/tables/<name> for tables inside the release")
    if dest.exists() or source in dest.parents:
        raise FileExistsError(f"Choose a separate new table directory: {dest}")
    meta = read_bundle(source, config)
    # Recomputed entries must use the same DPS reference as the retained nodes.
    # A different event-scale choice is applied analytically by HardTables.
    config["hard"]["mu0_GeV"] = meta["hard"]["mu0_GeV"]
    version, grid = meta["format_version"], meta["grid"]
    if version not in (3, TABLE_FORMAT_VERSION):
        raise ValueError("H refinement requires a geometry table (format 3 or 4)")
    validate_axes(grid, config)
    geometry = HardTables(source, config).geometry
    plan_file = Path(plan_path).resolve()
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    if set(plan) - {"harmonics", "nodes", "centers", "node_budget"}:
        raise ValueError("Unknown H refinement plan field")
    paths = [plan_file.parent / filename for filename in plan.get("harmonics", [])]
    refiner = InelasticRefinement(config, paths)
    axes = grid_axes(grid, "H")
    midpoints = grid_axes(grid, "H", centers=True)
    nodes = np.empty(geometry.nodes.shape, dtype=H_INELASTIC_DTYPE)
    old_values = geometry.nodes[geometry.value_field]
    nodes[H_INELASTIC_FIELD] = old_values
    nodes["W4_error"] = geometry.nodes["W4_error"]
    cells = geometry.cells.copy()
    eps = 8 * np.finfo(np.float64).eps
    if version == 3:
        exact_elastic = elastic_grid(axes, refiner.dipole)
        nodes[H_INELASTIC_FIELD] -= exact_elastic
        nodes["W4_error"] += eps * (abs(old_values) + abs(exact_elastic))
    points = requests(plan.get("nodes", []), nodes.shape)
    centers = requests(plan.get("centers", []), cells.shape)
    if "node_budget" in plan:
        budget = plan["node_budget"]
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("node_budget must be a positive finite absolute error")
        for index in zip(*np.nonzero(nodes["W4_error"] > budget)):
            points.setdefault(index, (budget, None))
    upgraded = 0
    stages = {}
    for index, (budget, retained) in points.items():
        floor = 0.0 if retained is None else retained
        if nodes["W4_error"][index] + floor <= budget:
            nodes["W4_error"][index] += floor
            continue
        coords = tuple(axis[i] for axis, i in zip(axes, index))
        value, error, stage, order = refiner.evaluate(coords, budget, retained)
        nodes[index] = value, error
        stages[f"{stage}/{order}"] = stages.get(f"{stage}/{order}", 0) + 1
        upgraded += 1

    interpolator = InelasticInterpolation(axes, nodes)
    correction = nodes[H_INELASTIC_FIELD] - old_values
    checked_centers = geometry.checked_centers
    if checked_centers is None:
        if np.any(correction):
            previous = geometry.quintic.cell_centers(midpoints)
            cells["residual"] += abs(interpolator.cell_centers(midpoints) - previous)
    else:
        # Preserve the linear diagnostics for legacy cells and carry the
        # quintic residual forward only where that midpoint was checked.
        middle_elastic = elastic_grid(midpoints, refiner.dipole) if version == 3 else None
        for plane in range(cells.shape[0]):
            shift = corner_mean(correction, plane)
            if middle_elastic is not None:
                shift = shift + middle_elastic[plane]
                cells["center_error"][plane] += eps * abs(middle_elastic[plane])
            cells["residual"][plane] += abs(shift)
        for index in checked_centers:
            coords = tuple(axis[i] for axis, i in zip(midpoints, index))
            value, _ = interpolator.evaluate(coords, with_error=False)
            previous, _ = geometry.quintic.evaluate(coords, with_error=False)
            cells["residual"][index] = geometry.cells["residual"][index] + abs(value - previous)
    for index, (budget, retained) in centers.items():
        coords = tuple(axis[i] for axis, i in zip(midpoints, index))
        value, error, stage, order = refiner.evaluate(coords, budget, retained)
        interp, _ = interpolator.evaluate(coords, with_error=False)
        cells[index] = abs(value - interp), error
        stages[f"{stage}/{order}"] = stages.get(f"{stage}/{order}", 0) + 1

    values = nodes[H_INELASTIC_FIELD]
    estimates = (nodes["W4_error"], cells["residual"], cells["center_error"])
    if not np.isfinite(values).all() or any(not np.isfinite(e).all() or np.any(e < 0) for e in estimates):
        raise ArithmeticError("The revised H table contains invalid data")
    meta.update(format_version=TABLE_FORMAT_VERSION, H_representation=H_INELASTIC_REPRESENTATION)
    if checked_centers is not None:
        checked_centers = checked_centers | centers.keys()
    if checked_centers is None or checked_centers:
        meta["H_cell_interpolation"] = H_QUINTIC_INTERPOLATION
        if checked_centers is None or len(checked_centers) == cells.size:
            meta.pop("H_checked_centers", None)
        else:
            meta["H_checked_centers"] = sorted(checked_centers)
    meta["H_refinement"] = {
        "source_format": version, "nodes_reused": nodes.size - upgraded, "nodes_recomputed": upgraded,
        "midpoints_recomputed": len(centers), "coordinate_rules": [p.name for p in paths],
        "recomputations_by_coordinate_level_and_DPS_order": stages,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{dest.name}.", dir=dest.parent) as scratch:
        bundle = Path(scratch) / "tables"
        bundle.mkdir()
        np.save(bundle / table_filename("H"), nodes, allow_pickle=False)
        np.save(bundle / table_filename("H", cells=True), cells, allow_pickle=False)
        for midpoint in (False, True):
            link_or_copy(source / table_filename("S", version, cells=midpoint),
                         bundle / table_filename("S", cells=midpoint))
        for name in panel_files(meta):
            link_or_copy(source / name, bundle / name)
        (bundle / "manifest.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        HardTables(bundle, config)
        if dest.exists():
            raise FileExistsError(f"Choose a separate new table directory: {dest}")
        bundle.rename(dest)
    return dest
