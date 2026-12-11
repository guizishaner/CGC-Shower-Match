"""Compare seeded calculations of the working tree with commit 7c3bacf.

Run with PYTHONPATH=. python -B tests/reorganization_check.py. The reference is a checkout of
commit 7c3bacf at tests/build/original_source, made with
    git worktree add tests/build/original_source 7c3bacf
if it is missing. Results are written to tests/build/reorganization.
"""

from dataclasses import asdict, is_dataclass
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tests/build/reorganization"
REFERENCE_COMMIT = "7c3bacf"
REFERENCE = ROOT / "tests/build/original_source"


def probe(source):
    sys.path.insert(0, str(source))
    import mpmath as mp
    import numpy as np

    legacy = source != ROOT

    def symbol(old, new, name):
        return getattr(import_module("generator." + (old if legacy else new)), name)

    load = symbol("config", "config", "load")
    configure = symbol("runtime", "config", "configure")
    bank = symbol("sampling.proposals", "events.sampling", "bank")
    parameters = symbol("io.model", "programs", "parameters")
    fragmentation = symbol("io.model", "programs", "fragmentation")
    MGBW = symbol("inputs.dipole", "hard.models", "MGBW")
    real_point = symbol("io.requests", "events.partons", "real_point")
    prepared_H = symbol("io.requests", "events.partons", "prepared_H")
    local_region = symbol("matching.real_counter", "events.phase_space", "local_region")
    from_unit = symbol("sampling.geometry", "events.phase_space", "from_unit")
    to_unit = symbol("sampling.geometry", "events.phase_space", "to_unit")
    log_jacobian = symbol("sampling.geometry", "events.phase_space", "log_abs_jacobian")
    transverse_pair = symbol("hard.table_coefficients", "events.phase_space", "transverse_pair")
    # Both versions use the reference card, which includes the old validator's inputs.
    config = load(REFERENCE / "configs/confirmed_native_pp5360.json")
    configure(config)
    result = {"parameters": parameters(config), "fragmentation": fragmentation(config)}
    # One flavour supplies at least two draws in every extended-window strip.
    config["sampling"].update(total_events=60, s_events=12, flavors=[2])
    draws = bank(config, source / "configs/proposal_D.json") if legacy else bank(config)
    # Compare the original hard draws. The reference predates the separate S_g seed.
    result["hard_pt_window"] = [
        {k: v for k, v in draw.items() if k != "sg_seed_sequence"} for draw in draws
    ]
    pairs = []
    for draw in draws:
        if draw["category"] == "H":
            point = real_point(draw["point"])
            prepared = prepared_H(point, draw["pdg"], -2)
            if not legacy:
                # The reference version returned (prepared, cap); cap is prepared["meta"]["cap"].
                prepared = (prepared, prepared["meta"]["cap"])
            pairs.append((local_region(point), prepared))
    result["hard_pt_window_partons"] = pairs
    units = np.random.default_rng(20261203).uniform(.05, .95, (32, 5))
    variables = from_unit(units)
    result["phase_space"] = (variables, to_unit(variables), log_jacobian(units))
    result["transverse_pairs"] = [transverse_pair(p, q, phi) for p, q, phi in
                                  ((1., 1., np.pi), (2., 3., .4), (5., 4., -1.2))]
    model = MGBW(config["target"])
    result["dipole"] = [(model.beta(x), model.S_F(r, x), model.N(r, x), model.S(r, x))
                        for x in (.0001, .001, .01) for r in (0., 1e-7, .2, 3.)]

    def encode(value):
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, mp.mpf):
            return mp.nstr(value, 110)
        raise TypeError(type(value))

    print(json.dumps(result, default=encode, sort_keys=True, allow_nan=False))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--probe":
        probe(Path(sys.argv[2]).resolve())
        return
    head = subprocess.check_output(["git", "-C", str(REFERENCE), "rev-parse", "HEAD"], text=True)
    if not head.startswith(REFERENCE_COMMIT):
        raise SystemExit(f"{REFERENCE} is at {head.strip()}, not commit {REFERENCE_COMMIT}")
    WORK.mkdir(parents=True, exist_ok=True)
    for label, source in (("before", REFERENCE), ("after", ROOT)):
        env = dict(os.environ, PYTHONPATH=str(source))
        output = subprocess.check_output([sys.executable, "-B", str(Path(__file__).resolve()),
                                          "--probe", str(source)], env=env, cwd=source)
        (WORK / (label + "_calculations.json")).write_bytes(output)
    before = json.loads((WORK / "before_calculations.json").read_text())
    after = json.loads((WORK / "after_calculations.json").read_text())
    assert before == after, [key for key in before if before[key] != after.get(key)]
    print("60 seeded draws, 48 prepared parton pairs, 32 phase-space points, "
          "3 transverse pairs and 12 dipole inputs match commit " + REFERENCE_COMMIT + ".")


if __name__ == "__main__":
    main()
