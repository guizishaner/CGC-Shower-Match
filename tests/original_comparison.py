"""Run the same hard draws through the original commit and the current sources, and compare.

    python -B tests/original_comparison.py run --source <tree> --label <name> --build <cmake build>
        --pythia <pythia8318> --lhapdf <lhapdf> --pdfsets <LHAPDF data folder>
    python -B tests/original_comparison.py compare <label> <label>

"run" imports `generator` from --source, which is either a checkout of commit 7c3bacf or the
working tree, together with that tree's own C++ build. It processes 7 hard draws with
point(): 2 Born draws, 3 real-emission draws inside the local counter window (one with both
ISR and FSR counters, one with FSR only, one with neither), 1 outside it, and 1 with no
table value. Each draw runs 2 histories and 2 fragmentations through every C++ program.
It then runs replicate() with 8 Sobol points per region and flavour. Hard tables and the
PDF are fixed stubs; the PDF values come from LHAPDF through first_rates.so. "compare"
requires equal SHA-256 hashes of every file written, after replacing absolute paths and
dropping the wall-clock time from RESULT.json.
"""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys

TESTS = Path(__file__).resolve().parent
WORK = TESTS / "build" / "original_comparison"
CURRENT = {"pipeline": "events.run", "replicate": "events.run", "runtime": "config",
           "model": "programs", "rates": "events.matching", "estimate": "hard.common_fraction"}
ORIGINAL = {"pipeline": "pipeline", "replicate": "matching.outside", "runtime": "runtime",
            "model": "io.model", "rates": "matching.first_rates", "estimate": "hard.confirmed"}


def environment(args):
    libs = [args.build / "lib", args.pythia / "lib", args.lhapdf / "lib"]
    return {"LD_LIBRARY_PATH": ":".join(map(str, libs)),
            "PYTHIA8DATA": str(args.pythia / "share/Pythia8/xmldoc"),
            "LHAPDF_DATA_PATH": str(args.pdfsets)}


def stubs(native):
    import mpmath as mp

    class Member:
        q2Min = 1.0

        def xfxQ2(self, pdg, x, q2):
            return float(native.xf(pdg, x, q2)[0])

    class PDF:
        member = Member()

    class Projection:
        def integrate(self, pt, x, order, numeric=False):
            value = mp.mpf(pt) * x / order
            return (value, mp.mpf("1e-9")) if numeric else value

    class Tables:
        scheme = "fixed"
        s_xp_max = None

        def __init__(self, coefficient):
            self.coefficient = coefficient

        def evaluate(self, draw):
            return mp.mpf("0.003"), self.coefficient

        def gluon_projection(self, pdg):
            return Projection()

        def lookup(self, kind, pdg, coords):
            pt, x, xb = coords
            return {"Born": mp.mpf(2) + pt * x, "Born_error": mp.mpf("1e-4")}

        def coefficient_evaluator(self, pdg):
            return type("Evaluator", (), {"pdf": PDF()})()

    return PDF, Tables


def run(args):
    sys.path.insert(0, str(args.source))
    import mpmath as mp
    names = ORIGINAL if (args.source / "generator/pipeline.py").is_file() else CURRENT
    module = {k: importlib.import_module("generator." + v) for k, v in names.items()}
    assert Path(module["pipeline"].__file__).is_relative_to(args.source)
    from generator.config import load
    Estimate = module["estimate"].Estimate

    root = WORK / args.label
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    card = args.source / "configs/run.json"
    if not card.is_file():
        card = args.source / "configs/confirmed_native_pp5360.json"
    config = load(card)
    config["inputs"]["pdf_data_path"] = str(args.pdfsets)
    config["shower"].update(histories=2, fragments=2)
    module["runtime"].configure(config)
    (root / "native_parameters.tsv").write_text(module["model"].parameters(config))
    (root / "FRAGMENTATION.cmnd").write_text(module["model"].fragmentation(config))
    os.environ.update(GBW_NATIVE_PARAMETERS=str(root / "native_parameters.tsv"),
                      GBW_COUPLING_LIBRARY=str(args.build / "lib/libgbw_coupling.so"))
    env = environment(args)
    plan = {
        "rate_parent": str(args.build / "lib"),
        "parameters": str(root / "native_parameters.tsv"),
        "fragmentation": str(root / "FRAGMENTATION.cmnd"),
        "environment": {k: env[k] for k in ("PYTHIA8DATA", "LHAPDF_DATA_PATH")},
        "histories": 2, "fragments": 2, "case_slots_per_draw": 12,
        "rng_index_offset": 220000, "rng_index_stride": 1,
        "response_seed_base": 81000000, "response_seed_spacing": 100,
        "transport_binaries": {name: {"path": str(args.build / "bin/core" / name)}
                               for name in ("native_if", "pb_recoil", "pb_resume", "pb_boundary",
                                            "endstage", "gluon_fsr")},
        "measurement": config["measurement"],
    }
    native = module["rates"].Native(args.build / "lib/first_rates.so", args.pdfsets)
    PDF, Tables = stubs(native)
    born = Tables({"Born": mp.mpf("2.5"), "Born_error": mp.mpf("0.01"),
                   "Nq": Estimate(mp.mpf("1.5"), mp.mpf("0.02")),
                   "Ng": Estimate(mp.mpf("-0.75"), mp.mpf("0.03"))})
    real = Tables(Estimate(mp.mpf("3.5e-4"), mp.mpf("1e-6")))
    draws = [
        ("B_up", born, {"category": "B", "pdg": 2, "point": {"x": 0.05, "p": [3.0, -1.5]}}),
        ("B_down_bar", born, {"category": "B", "pdg": -1, "point": {"x": 0.12, "p": [-2.0, 4.5]}}),
        ("H_local_ISR_FSR", real, {"category": "H", "pdg": 2, "point": {
            "x1": "0.001", "x2": "0.0002", "p1": [3.0, 0.5], "p2": [3.0, 1.0]}}),
        ("H_local_FSR", real, {"category": "H", "pdg": -1, "point": {
            "x1": "0.002", "x2": "0.002", "p1": [3.0, 0.5], "p2": [0.6, 0.1]}}),
        ("H_local_none", real, {"category": "H", "pdg": 2, "point": {
            "x1": "0.05", "x2": "0.03", "p1": [3.0, 0.5], "p2": [-1.5, 0.8]}}),
        ("H_outside", real, {"category": "H", "pdg": 1, "point": {
            "x1": "0.05", "x2": "0.04", "p1": [0.5, 0], "p2": [-0.4, 0]}}),
        ("no_table_value", Tables(None), {"category": "H", "pdg": 2, "point": {
            "x1": "0.05", "x2": "0.03", "p1": [3.0, 0.5], "p2": [-1.5, 0.8]}}),
    ]
    for number, (name, tables, draw) in enumerate(draws):
        draw = dict(draw, key=name, N=1000, proposal_density="0.25", index=3 + number,
                    global_index=number, native_seed=765000000 + 128 * number,
                    independent_covariance_group=number)
        module["pipeline"].point(root, config, draw, plan, tables, PDF())
        print(name, "done", flush=True)
    replicate(args, root, config, plan, module, PDF, Tables)
    replace = [(str(root), "<RUN>"), (str(args.build), "<BUILD>"), (str(args.pythia), "<PYTHIA>"),
               (str(args.lhapdf), "<LHAPDF>"), (str(args.pdfsets), "<PDFSETS>"),
               (str(args.source), "<SOURCE>")]
    files = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and not p.is_symlink()):
        data = path.read_bytes()
        if path.name == "RESULT.json":
            result = json.loads(data)
            result.pop("wall_seconds", None)
            data = json.dumps(result, sort_keys=True).encode()
        for old, new in replace:
            data = data.replace(old.encode(), new.encode())
        files[str(path.relative_to(root))] = hashlib.sha256(data).hexdigest()
    (root.parent / f"{args.label}.json").write_text(json.dumps(files, indent=1) + "\n")
    print(f"{len(files)} files written")


def replicate(args, root, config, plan, module, PDF, Tables):
    from copy import deepcopy
    import mpmath as mp
    Estimate = module["estimate"].Estimate

    run = root / "outside_run"
    run.mkdir()
    (run / "build").symlink_to(args.build, target_is_directory=True)
    config = deepcopy(config)
    config["server"].update(pythia8_root=str(args.pythia), lhapdf_root=str(args.lhapdf))
    config["run"].update(output_root=str(root), kernel_cache=str(root / "kernels"))
    config["sampling"]["counterterm"].update(sobol_power=3, responses=4)
    (run / "CONFIG.json").write_text(json.dumps(config, indent=2))
    for name in ("native_parameters.tsv", "FRAGMENTATION.cmnd"):
        (run / name).write_text((root / name).read_text())
    (run / "PLAN.json").write_text(json.dumps(dict(plan, parameters=str(run / "native_parameters.tsv"),
                                                   fragmentation=str(run / "FRAGMENTATION.cmnd"))))

    class OutsideTables(Tables):
        def __init__(self, directory, cfg):
            super().__init__(Estimate(mp.mpf("3.5e-4"), mp.mpf("1e-6")))

    class KeptDirectory:
        """Keep each temporary folder under the run, numbered in creation order."""
        count = 0

        def __init__(self, prefix, dir=None):
            KeptDirectory.count += 1
            self.path = run / "temporary" / f"{KeptDirectory.count:05}-{prefix.rstrip('-')}"

        def __enter__(self):
            self.path.mkdir(parents=True)
            return str(self.path)

        def __exit__(self, *error):
            return False

    outside = module["replicate"]
    outside.HardTables = OutsideTables
    outside.TemporaryDirectory = KeptDirectory
    outside.replicate(run, 0)
    print("replicate done", flush=True)


def compare(first, second):
    a, b = (json.loads((WORK / f"{label}.json").read_text()) for label in (first, second))
    keys = a.keys() | b.keys()
    changed = sorted(k for k in keys if a.get(k) != b.get(k))
    print(f"{len(keys)} files, {len(changed)} differ")
    for name in changed[:20]:
        print("  differs:", name)
    if changed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "compare"))
    parser.add_argument("labels", nargs="*")
    for name in ("source", "build", "pythia", "lhapdf", "pdfsets"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--label")
    args = parser.parse_args()
    if args.action == "compare":
        compare(*args.labels)
        return
    for name in ("source", "build", "pythia", "lhapdf", "pdfsets"):
        setattr(args, name, getattr(args, name).resolve())
    env = environment(args)
    if os.environ.get("LD_LIBRARY_PATH", "").split(":")[0] != env["LD_LIBRARY_PATH"].split(":")[0]:
        os.environ.update(env)
        os.execv(sys.executable, [sys.executable, "-B", *sys.argv])
    os.environ.update(env)
    run(args)


if __name__ == "__main__":
    main()
