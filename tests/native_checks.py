"""Build PB programs, record their outputs once, or compare with that recording."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import mkdtemp


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "tests" / "build"
INPUTS = ROOT / "tests" / "native_inputs"
RECORDING = ROOT / "tests" / "native_baseline.json"


def environment(args):
    env = os.environ.copy()
    paths = [args.build / "lib", args.pythia / "lib", args.lhapdf / "lib"]
    if args.system:
        paths.append(args.system / "usr/lib/x86_64-linux-gnu")
    env["LD_LIBRARY_PATH"] = ":".join(map(str, paths)) + ":" + env.get("LD_LIBRARY_PATH", "")
    return env


def build(args):
    version = (args.pythia / "include/Pythia8/Pythia.h").read_text()
    if "#define PYTHIA_VERSION_INTEGER 8318" not in version:
        raise ValueError("The native baseline requires PYTHIA 8.318")
    flags = f"-I{args.system / 'usr/include'}" if args.system else ""
    args.build.mkdir(parents=True, exist_ok=True)
    commands = [[str(args.cmake), "-S", str(ROOT), "-B", str(args.build),
                 "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG",
                 f"-DCMAKE_CXX_FLAGS={flags}", f"-DPYTHIA8_ROOT={args.pythia}",
                 f"-DLHAPDF_ROOT={args.lhapdf}"],
                [str(args.cmake), "--build", str(args.build), "--target",
                 "pb_recoil", "pb_resume", "pb_boundary", "--", f"-j{args.jobs}"]]
    for i, command in enumerate(commands):
        with (WORK / f"native_build_{i}.log").open("w") as log:
            subprocess.run(command, env=environment(args), stdout=log, stderr=subprocess.STDOUT, check=True)


def run_case(args, destination, name, executable, seed, mode, trace=None):
    folder = destination / name
    folder.mkdir()
    command = [args.build / "bin/core" / executable, INPUTS / "INPUT.tsv",
               INPUTS / f"META_{seed}.txt", INPUTS / "parameters.tsv", folder, mode]
    if trace:
        command.append(trace)
    with (folder / "run.log").open("w") as log:
        process = subprocess.run(list(map(str, command)), env=environment(args), stdout=log,
                                 stderr=subprocess.STDOUT, timeout=180)
    result = {"returncode": process.returncode, "files": {}}
    for path in sorted(folder.iterdir()):
        data = path.read_bytes().replace(str(folder).encode(), b"<OUTPUT>")
        data = data.replace(str(destination).encode(), b"<RUN>")
        data = data.replace(str(ROOT).encode(), b"<ROOT>")
        result["files"][path.name] = hashlib.sha256(data).hexdigest()
    if process.returncode == 0:
        with (folder / "summary.tsv").open() as stream:
            summary = dict(csv.reader(stream, delimiter="\t"))
        if float(summary["closure"]) > 1e-12 or float(summary["shell"]) > 1e-12:
            raise AssertionError(f"{name}: four-momentum checks failed")
        if summary["colour_closed"] != "1":
            raise AssertionError(f"{name}: colour check failed")
        result["observations"] = {key: summary[key] for key in ("PB_count", "closure", "shell", "colour_closed")}
    print(name, result["returncode"], result.get("observations", {}), flush=True)
    return result


def run(args):
    if args.action == "record":
        destination = WORK / "native_before"
        destination.mkdir(exist_ok=False)
    else:
        destination = Path(mkdtemp(prefix="native_after_", dir=WORK))
    result = {}
    for executable in ("pb_recoil", "pb_resume"):
        for seed in (12345, 54321):
            for mode in ("zero", "one", "full"):
                name = f"{executable}_{seed}_{mode}"
                result[name] = run_case(args, destination, name, executable, seed, mode)
                if result[name]["returncode"]:
                    raise RuntimeError(f"Baseline case failed: {name}; inspect {destination / name / 'run.log'}")
    # An actual accepted first emission supplies a consistent clock and RNG prefix.
    for seed in (54321,):
        trace = destination / f"pb_recoil_{seed}_one/PB_trials.tsv"
        with trace.open() as stream:
            if not any(row["decision"] == "ACCEPT" for row in csv.DictReader(stream, delimiter="\t")):
                raise AssertionError("The prefix test requires an accepted emission")
        for executable in ("pb_resume", "pb_boundary"):
            name = f"{executable}_{seed}_prefix"
            result[name] = run_case(args, destination, name, executable, seed, "full", trace)
            if result[name]["returncode"] not in ((0, 3) if executable == "pb_boundary" else (0,)):
                raise RuntimeError(f"Prefix case failed: {name}; inspect its run.log")
    if args.action == "record":
        with RECORDING.open("x") as stream:
            json.dump({"cases": result}, stream, indent=2)
            stream.write("\n")
    else:
        before = json.loads(RECORDING.read_text())["cases"]
        if result != before:
            changed = [key for key in result.keys() | before.keys() if result.get(key) != before.get(key)]
            raise AssertionError(f"Native outputs changed: {changed}")
        print(f"All {len(result)} native cases match their recordings.")
    (destination / "results.json").write_text(json.dumps({"cases": result}, indent=2) + "\n")
    print(f"Outputs: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("build", "record", "check"))
    parser.add_argument("--pythia", type=Path, required=True)
    parser.add_argument("--lhapdf", type=Path, required=True)
    parser.add_argument("--cmake", type=Path, required=True)
    parser.add_argument("--system", type=Path)
    parser.add_argument("--build", type=Path, default=WORK / "native")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    for key in ("pythia", "lhapdf", "cmake", "system", "build"):
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    if args.action == "build":
        build(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
