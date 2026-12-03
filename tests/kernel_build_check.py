"""Compare the coordinate and H projection kernels built by CMake with the former direct builds.

    CMAKE=/path/to/cmake PYTHONPATH=. python -B tests/kernel_build_check.py

Each library is compiled twice: with the compiler command that coordinate_cache.py and
h_coordinates.py ran before step 5, and through event_evolution/kernels/CMakeLists.txt.
Every output on the fixed inputs below must agree bit for bit.
"""

import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from generator.kernels.coordinate import SOURCE
from generator.kernels.coordinate import CoordinateIntegral
from generator.kernels.build import build_kernel

CXX = os.environ.get("CXX", "c++")
CPP = SOURCE / "event_evolution/src/coordinate_kernel.cpp"
PROJECTION = SOURCE / "event_evolution/src/projection_kernel.cpp"
INCLUDE = SOURCE / "event_evolution/include"
FORMER = {
    "coordinate": [CXX, "-std=c++17", "-O3", "-fPIC", "-shared", "-I", str(INCLUDE), str(CPP)],
    "coordinate_no_contract": [CXX, "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                               "-I", str(INCLUDE), str(CPP)],
    "projection": [CXX, "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared", str(PROJECTION)],
}


def coordinate_outputs(library):
    recipe = json.loads((SOURCE / "configs/mgbw_coordinate_grid.json").read_text())
    out = []
    spec = recipe["coarse"]
    engine = CoordinateIntegral(library, spec["modes"], spec["theta"], spec["split_scale"])
    r = np.asarray(spec["r"])[::30]
    for d in np.asarray(spec["d"])[[0, 10, 50]]:
        out.append(engine.modes(float(d), r, spec["inner"], orthogonal=True))
    return out


def projection_outputs(library):
    lib = ct.CDLL(str(library))
    rng = np.random.default_rng(20261203)
    count, modes, size = 7, 300, 40
    arguments = np.ascontiguousarray(rng.uniform(0, 250, count))
    bessel = np.zeros(count * (modes + 1))
    lib.h_bessel_factors(count, arguments.ctypes, modes, bessel.ctypes)
    k = np.ascontiguousarray(rng.uniform(0.1, 30, count))
    phase = np.ascontiguousarray(rng.normal(size=count * (modes + 1)))
    r = np.ascontiguousarray(np.linspace(0.05, 8, size))
    radial = np.ascontiguousarray(rng.normal(size=size * (modes + 1) * 4))
    projected = np.zeros(count * 15)
    lib.h_project_modes(count, k.ctypes, phase.ctypes, modes, size, r.ctypes, radial.ctypes,
                        projected.ctypes)
    lib.h_finite_companion.restype = ct.c_double
    n = np.ascontiguousarray(np.linspace(0.01, 6, 50))
    weights = [np.ascontiguousarray(rng.uniform(size=50)) for _ in range(2)]
    theta = np.linspace(0, 2 * np.pi, 33)[:-1]
    cosine, sine = np.ascontiguousarray(np.cos(theta)), np.ascontiguousarray(np.sin(theta))
    angular = np.ascontiguousarray(np.full(32, 1 / 32))
    companion = [lib.h_finite_companion(ct.c_double(p), ct.c_double(.7), ct.c_double(-.4),
                                        ct.c_double(1.3), 50, n.ctypes, weights[0].ctypes,
                                        weights[1].ctypes, 32, cosine.ctypes, sine.ctypes,
                                        angular.ctypes) for p in (.2, 1.5, 4.)]
    return [bessel, projected, np.array(companion)]


def main():
    with TemporaryDirectory(dir=SOURCE / "tests" / "build") as folder:
        folder = Path(folder)
        for target, command in FORMER.items():
            former, cmake = folder / f"former_{target}.so", folder / f"cmake_{target}.so"
            subprocess.run(command + ["-o", str(former)], check=True)
            build_kernel(target, cmake)
            evaluate = projection_outputs if target == "projection" else coordinate_outputs
            a, b = evaluate(former), evaluate(cmake)
            values = sum(x.size for x in a)
            equal = len(a) == len(b) and all(x.tobytes() == y.tobytes() for x, y in zip(a, b))
            print(f"{target}: {values} values, bitwise equal: {equal}", flush=True)
            if not equal:
                raise AssertionError(f"{target} output changed")


if __name__ == "__main__":
    main()
