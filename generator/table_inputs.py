"""Validate and pin the two immutable hard tables used by an event run."""

import json
import os
import shutil
from pathlib import Path

from .hard.single_interpolation import panel_files
from .hard.table_geometry import SUPPORTED_TABLE_VERSIONS, table_filename
from .inputs.dipole import width_parameters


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
