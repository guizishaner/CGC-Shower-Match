# Behavior and build checks

Run from the repository root, using a Python environment with the dependencies
declared in `pyproject.toml`:

```bash
PYTHONPATH=. python -B -m unittest discover -s tests -v
```

`test_behavior.py` checks seed intersections against explicit seed sets,
configuration acceptance and rejection, signed-response cancellation and
normalization, incomplete responses, and interrupted journal recovery.

`fixtures.py` generates small format-4 tables from known analytic functions.
The table tests exercise file loading, manifest validation, input copying,
coverage rejection, and S and H geometry interpolation. These synthetic tables
do not validate physical hard coefficients or native execution.

`record_python_baseline.py` creates `python_baseline.json` once, before
production code changes. Keep that recording unchanged during cleanup.

`native_inputs/` contains a fixed two-parton event, parameters and two seeds.
`native_checks.py` builds the three PB programs, records outputs once, or
compares their output-file hashes with `native_baseline.json`. Absolute output
paths are normalized before hashing; numeric contents are unchanged. Successful
cases also require four-momentum closure and mass-shell residuals at most
`1e-12`, and closed colours.

The 14 recorded cases cover `pb_recoil` and `pb_resume` with two seeds in
`zero`, `one` and `full` modes, plus restarting both `pb_resume` and
`pb_boundary` from an accepted emission. The `pb_boundary` case returns 3,
`PB_BOUNDARY_NOT_APPLICABLE`; it checks rejection, **not successful boundary
completion**. A known working boundary input and trace are still needed before
changing the boundary calculation. These checks also do not establish equality
of production physics distributions or exercise every executable-specific
branch.

The native checks need PYTHIA **8.318**, LHAPDF, Boost headers, CMake and a C++17
compiler. Set the dependency paths explicitly, for example:

```bash
python -B tests/native_checks.py build \
  --pythia /path/to/pythia8318 --lhapdf /path/to/lhapdf --cmake /path/to/cmake
python -B tests/native_checks.py check \
  --pythia /path/to/pythia8318 --lhapdf /path/to/lhapdf --cmake /path/to/cmake
```

`bootstrap_native.sh` optionally downloads the pinned PYTHIA release and Ubuntu
24.04 packages into ignored `tests/build/dependencies/`, without installing
system packages. It needs network access, Git, `apt-get`, `dpkg-deb` and a build
toolchain. LHAPDF must be supplied separately. With those unpacked packages,
also pass `--system tests/build/dependencies/system` and use its
`usr/bin/cmake`.

`record_native_provenance.py` records the original native source and dependency
hashes. `make_native_inputs.py` creates the fixed event inputs once;
`find_boundary_input.py` is an optional search for a successful boundary input,
and raises an error if none of its candidates work. Neither script is part of
the passing regression checks. Preserve all original recordings during cleanup.

To inspect imports, including imports inside functions:

```bash
python -B tests/import_graph.py
```

`import_cycles_before.json` records the five groups before cleanup. Add
`--check` to require zero cycles; the current 36-module package satisfies it.

`kernel_build_check.py` compares the three standalone libraries built through
CMake with direct builds using their original compiler flags. It requires
bit-identical outputs for 588 values from each coordinate library and 2215
values from the projection library:

```bash
CMAKE=/path/to/cmake PYTHONPATH=. python -B tests/kernel_build_check.py
```

`reorganize_sources.py` records the sources once under the ignored
`tests/build/reorganization/before/`, then produces the consolidated source
layout from that snapshot. `reorganization_check.py` compares seeded sampling,
parton preparation, phase-space transformations and dipole values with those
saved sources. Both result files remain next to the snapshot:

```bash
PYTHONPATH=. python -B tests/reorganization_check.py
```

`STEP1.md` and `STEP2.md` describe the layout at those completed steps.
See [ORGANIZATION.md](../ORGANIZATION.md) for the current layout.

