# CGC Shower Match

MGBW charged-hadron event generator with signed S and H weights, native
PYTHIA showering, small-x PB evolution, and Lund fragmentation.

## Setup

The simulation runs on Linux with a C++17 compiler, CMake **3.16+** (required by
event_evolution/kernels/CMakeLists.txt), PYTHIA **8.318**, LHAPDF **6.5.6** with its
Python bindings, and Python **3.10+**. Install the NNPDF40MC_nlo_as_01180 PDF set,
member 0, in your LHAPDF data directory.

This version was tested with GCC 13.3.0, CMake 3.28.3, Python 3.12.3, numpy 2.5.5,
scipy 1.18.1, numba 0.68.1, mpmath 1.4.1 and matplotlib 3.11.2.

Install the Python package and set the locations for your installation.

```bash
python -m pip install -e .
export PYTHIA8_ROOT=/absolute/path/to/pythia8318
export LHAPDF_ROOT=/absolute/path/to/lhapdf656
export LHAPDF_DATA_PATH=/absolute/path/to/lhapdf-data
export LD_LIBRARY_PATH="$LHAPDF_ROOT/lib:$PYTHIA8_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GBW_OUTPUT_ROOT=/absolute/path/to/output
```

If Python needs the location of your LHAPDF bindings, add the directory
that contains the importable module to PYTHONPATH.

## Generate tables and spectra

Run the included workflow with a new output directory and the desired
number of table workers.

```bash
bash scripts/reproduce.sh "$GBW_OUTPUT_ROOT" 8
```

The workflow builds the coordinate kernels, hard tables and native
executables before generating and analyzing the events. The 5.36 TeV
preset and table grids are under configs/. On a Slurm cluster,
scripts/build_tables_slurm.sh and scripts/run_paired_slurm.sh expose the
parallel stages. See THIRD_PARTY_NOTICES.md for dependency notices.

[ORGANIZATION.md](ORGANIZATION.md) describes the command order, Python packages,
C++ programs and run folders. Python is grouped into `kernels/`, `hard/`,
`tables/`, `events/` and `analysis/`.
