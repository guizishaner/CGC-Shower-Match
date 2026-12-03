"""Record native sources and installed libraries before production changes."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from native_checks import ROOT
from native_checks import WORK


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pythia", type=Path, required=True)
    parser.add_argument("--lhapdf", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=WORK / "native")
    args = parser.parse_args()
    sources = [ROOT / "CMakeLists.txt", ROOT / "event_evolution/CMakeLists.txt"]
    sources.extend(path for path in (ROOT / "event_evolution").rglob("*")
                   if path.is_file() and path.suffix in (".hpp", ".h", ".cpp", ".cc"))
    result = {
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {str(path.relative_to(ROOT)): digest(path) for path in sorted(sources)},
        "input_sha256": {str(path.relative_to(ROOT)): digest(path)
                         for path in sorted((ROOT / "tests/native_inputs").iterdir()) if path.is_file()},
        "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
        "pythia_release": "8.318",
        "pythia_release_git_commit": "1e5ae092f8629cab19646fec03338ab2c47fec31",
        "library_sha256": {"libpythia8.so": digest(args.pythia / "lib/libpythia8.so"),
                           "libLHAPDF.so": digest(args.lhapdf / "lib/libLHAPDF.so")},
        "executable_sha256": {name: digest(args.build / "bin/core" / name)
                              for name in ("pb_recoil", "pb_resume", "pb_boundary")},
        "compile_flags": "-I<Boost include directory> -O2 -DNDEBUG -std=gnu++17 -O2",
    }
    with (ROOT / "tests/native_provenance.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
