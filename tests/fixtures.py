"""Small analytic tables and signed responses, independent of native libraries."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile

import numpy as np

from generator.config import load
from generator.tables import H_AXES
from generator.tables import H_CELL_DTYPE
from generator.tables import H_GEOMETRY_AXES
from generator.tables import H_INELASTIC_DTYPE
from generator.tables import H_INELASTIC_FIELD
from generator.tables import H_INELASTIC_REPRESENTATION
from generator.tables import S_AXES
from generator.tables import S_FIELDS
from generator.tables import TABLE_FORMAT_VERSION
from generator.tables import table_filename
from generator.files import save


ROOT = Path(__file__).resolve().parents[1]


def temporary_directory():
    directory = ROOT / "tests" / "build"
    directory.mkdir(exist_ok=True)
    return tempfile.TemporaryDirectory(dir=directory)


def configuration():
    return load(ROOT / "configs" / "confirmed_native_pp5360.json")


def inclusive_values(flavor, p, x, xb):
    """An affine function in physical coordinates, exactly linearly interpolable."""
    value = 10 + flavor + 2 * p + 3 * x + 4 * xb
    return value, -2 * value, 3 * value


def inelastic_value(p, q, phi, xh):
    """A positive function with affine logarithm in the mapped H coordinates."""
    return p * q * xh * np.exp(2 * np.sin(phi / 2) ** 2)


def table_bundle(directory, config):
    """Write a format-4 table with analytically known S and H geometry values."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    flavors = config["sampling"]["flavors"]
    single_axes = ([1., 3.], [.1, .9], [.001, .009])
    pair_axes = ([1., 3.], [2., 4.], [.2, .8], [.3, 2.], [.001, .009], [.1, .9])
    grid = {"flavors": flavors,
            "S": dict(zip(S_AXES, single_axes)), "H": dict(zip(H_AXES, pair_axes))}
    manifest = {
        "format_version": TABLE_FORMAT_VERSION,
        "hard": deepcopy(config["hard"]), "target": deepcopy(config["target"]),
        "numerics": deepcopy(config["numerics"]),
        "pdf": {"set": config["inputs"]["pdf_set"],
                "member": config["inputs"]["pdf_member"],
                "hard_force_positive": config["inputs"]["hard_force_positive"],
                "coupling": deepcopy(config["inputs"]["alpha_s"])},
        "grid": grid, "axis_order": {"S": ["flavors", *S_AXES], "H": ["flavors", *H_AXES]},
        "H_representation": H_INELASTIC_REPRESENTATION,
        "H_geometry_axes": list(H_GEOMETRY_AXES),
    }
    shape = (len(flavors), 2, 2, 2)
    data = np.zeros(shape, dtype=[(name, "<f8") for name in (*S_FIELDS, "Nq_error", "Ng_error")])
    for row, flavor in enumerate(flavors):
        for index in np.ndindex(2, 2, 2):
            coords = [axis[i] for axis, i in zip(single_axes, index)]
            for name, value in zip(S_FIELDS, inclusive_values(flavor, *coords)):
                data[(row, *index)][name] = value
    np.save(directory / table_filename("S"), data)
    np.save(directory / table_filename("S", cells=True),
            np.zeros((len(flavors), 1, 1, 1), dtype=[(name, "<f8") for name in S_FIELDS]))
    geometry = np.zeros((2, 2, 2, 2), dtype=H_INELASTIC_DTYPE)
    axes = [grid["H"][name] for name in H_GEOMETRY_AXES]
    for index in np.ndindex(geometry.shape):
        geometry[index][H_INELASTIC_FIELD] = inelastic_value(*[a[i] for a, i in zip(axes, index)])
    np.save(directory / table_filename("H"), geometry)
    np.save(directory / table_filename("H", cells=True), np.zeros((1, 1, 1, 1), dtype=H_CELL_DTYPE))
    save(directory / "manifest.json", manifest)
    return manifest


def response_point(directory, config):
    """Two histories, three fragments, and cancellation of weights of order 10^80."""
    config["shower"].update(histories=2, fragments=3)
    large = "1" + "0" * 80
    negative = "-" + "9" * 79 + "7"  # -(10^80 - 3), so the signed sum is 3.
    requests = [{"key": "positive", "kind": "Sq", "terms": [{"weight": large, "error": "0"}]},
                {"key": "negative", "kind": "H", "terms": [{"weight": negative, "error": "0"}]}]
    counts = {"triggers": 1, "associates": 2, "pairs": 3,
              "bins15": [3] + [0] * 23,
              "single_pt": [1] * (len(config["measurement"]["single_pt_edges_GeV"]) - 1),
              "single_eta": [2] * (len(config["measurement"]["eta_edges"]) - 1)}
    responses = [{"state": request["key"], "shower": {},
                  "records": [{"counts": deepcopy(counts), "physical": {"closure": 0, "shell": 0}}
                              for _ in range(3)]}
                 for request in requests for _ in range(2)]
    save(directory / "REQUESTS.json", requests)
    save(directory / "RESPONSES.json", responses)
    save(directory / "RESULT.json", {"status": "COMPLETE", "key": "draw", "hadron_records": 12,
                                    "support_zero": False})
    return counts


def lookup_snapshot(directory, config):
    from generator.tables.read import HardTables

    tables = HardTables(directory, config)
    result = {"single": [], "geometry": []}
    for flavor in config["sampling"]["flavors"]:
        for coords in ((1., .1, .001), (2., .4, .004), (3., .9, .009)):
            value = tables.lookup("S", flavor, coords)
            result["single"].append({"flavor": flavor, "coordinates": coords,
                                      "values": [float(value["Born"]), float(value["Nq"].value),
                                                 float(value["Ng"].value)],
                                      "errors": [float(value["Born_error"]), float(value["Nq"].error),
                                                 float(value["Ng"].error)]})
    for coords in ((1., 2., .2, .3, .001, .1), (2., 3., .4, 1., .004, .4),
                   (3., 4., .8, 2., .009, .9)):
        ranges, _ = tables.ranges("H", coords)
        value, residual = tables.geometry.interpolate(ranges, coords)
        result["geometry"].append({"coordinates": coords, "value": value, "residual": residual})
    # Normalize tuples to the JSON representation used by the recording.
    return json.loads(json.dumps(result))
