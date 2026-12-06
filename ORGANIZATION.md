# Code organization

## Command order

`gbw-generator` (or `python -m generator`) runs these stages in order;
`scripts/reproduce.sh` runs them all for the 5.36 TeV preset.

1. `build-kernels` writes the MGBW coordinate kernels to the kernel cache
   (`GBW_KERNEL_CACHE`, default `results/cache/mgbw`): `--part coordinate`
   writes `k1_coarse.npz`, `k1_fine.npz` and `k1_refined.npz`, `--part gluon`
   writes `angular_geometry.npz`, and `--part h` writes `k1_h/`. It compiles
   `event_evolution/kernels/CMakeLists.txt` and needs CMake (`CMAKE`, default
   `cmake` on the `PATH`) but neither PYTHIA nor LHAPDF.
2. `build-tables CONFIG --grid GRID` builds the signed hard coefficient tables
   (S: Born, Nq, Ng; H: finite inelastic four-point entries). `refine-h`
   recomputes selected H entries of an existing table.
3. `prepare CONFIG --tables TABLES --output RUN` validates the configuration,
   pins the tables, builds the C++ programs into `RUN/build`, and writes the
   hard draws and their shards.
4. `events RUN --task N` generates shard `N`; each shard can be resumed.
5. `counterterms RUN --replicate N` generates one replicate of the matching
   counterterm outside the H window.
6. `analyze RUN` writes the signed spectra of one run; `compare RUN1 RUN2
   --output DIR` compares two saturation widths.

`run` performs steps 3 to 5 and `analyze` for one run in one process.

## Python packages (`generator/`)

| Module or package | Responsibility |
| --- | --- |
| `cli.py`, `__main__.py` | Command-line entry points |
| `config.py` | Read and validate configurations; `configure` selects the settings for the process. Validation alone does not select them. |
| `files.py` | Reading and writing JSON files and tab-separated tables |
| `programs.py` | Native parameter files, fragmentation cards, environment and CMake execution |
| `kernels/build.py` | Build, shard and publish coordinate and gluon kernel caches |
| `kernels/coordinate.py` | Coordinate integration, cache loading and H quadrature recipes |
| `kernels/inclusive.py` | Inclusive radial integrals and quadrature rules |
| `kernels/four_point.py` | Four-point integrals, convergence rules and H projection |
| `hard/models.py` | MGBW dipole, LHAPDF densities and PYTHIA running coupling |
| `hard/common_fraction.py`, `hard/physical_fraction.py` | Hard coefficients under the two momentum-fraction conventions |
| `hard/coefficients.py` | Inclusive, real-emission and subtraction coefficients |
| `tables/__init__.py` | Shared table axes, field names and geometric conventions |
| `tables/build.py` | Distributed hard-table construction, including worker tasks |
| `tables/refine.py` | Refinement of selected H entries |
| `tables/read.py` | Table formats, interpolation, validation and input pinning |
| `events/run.py` | Prepare runs, process draws, resume shards and evaluate outside counterterms |
| `events/phase_space.py` | Kinematics, support and transformations of sampled variables |
| `events/sampling.py` | Seed allocation and the hard-draw bank |
| `events/proposals.py`, `events/densities.py` | Born and pair proposals, finite sampling windows and independent density evaluations |
| `events/partons.py` | Parton rows, colour classes, signed weights and requests; starts no program |
| `events/programs.py` | Input tables, execution and output conversion for the native event programs |
| `events/matching.py` | Native first-emission rates and inverse counters |
| `events/shower.py` | Local counter execution and shower histories for each request |
| `analysis/observables.py`, `analysis/statistics.py` | Hadron measurements and grouped statistical errors |
| `analysis/spectra.py`, `analysis/comparison.py`, `analysis/plots.py` | Analyze one run, compare two runs and draw plots |

There are 36 Python files, including six `__init__.py` files. The five
subpackages are `kernels`, `hard`, `tables`, `events` and `analysis`.

The package has no import cycles; `python tests/import_graph.py --check`
enforces this, counting imports inside functions.

To follow one hard draw, start at `events.run.point`:

1. `tables.evaluate(draw)` returns the target momentum fraction and hard
   coefficients. It returns no coefficient outside physical support. It first
   tries the saved table; missing coverage or insufficient interpolation
   precision invokes `HardTables.direct` at that point.
2. `events.shower.local_counters` evaluates the native ISR and FSR counters
   for a real-emission draw in `local_region`. It returns `None` otherwise.
3. `events.partons.requests` returns the shower requests and hard coefficient
   record. A Born draw produces `Sq_born` and `Sg_matched`. A real-emission
   draw produces the H colour-class requests and `finite_Sq`. Request formation
   writes no files; `point` writes `HARD.json` and `REQUESTS.json`.
4. `events.shower.run_response` processes each request and history. `Sg`
   uses gluon FSR; `H` uses PB recoil, joint ISR/FSR and a primordial kick;
   quark requests use joint ISR/FSR. Lund fragmentation follows each shower.
5. `events.run.physical_response` combines the signed responses, dividing by
   the configured history and fragmentation counts. `process_shard` writes
   the combined result to the event journal.

## C++ programs (`event_evolution/`)

`event_evolution/CMakeLists.txt` builds, under the `event_generator` target:

| Program or library | Source | Role |
| --- | --- | --- |
| `native_if` | `joint_shower.cpp` + modified PYTHIA showers | Joint ISR and FSR from the hard partons |
| `pb_recoil` | `pb_recoil.cpp`, `pb_shower.cpp` | Small-x PB evolution with recoil on the hard descendants |
| `pb_resume` | same sources, `PB_RESUME=1` | Continues a retained PB history; certified support and scale bounds, at most 8 panel refinements, `timeScore` left at zero |
| `pb_boundary` | `pb_boundary.cpp` | Continues a retained PB history on a narrow support interval |
| `gluon_fsr` | `gluon_shower.cpp` | FSR of the single-gluon state |
| `endstage` | `fragmentation.cpp` | Primordial transverse momentum and Lund fragmentation |
| `first_rates.so`, `libgbw_coupling.so` | `first_emission.cpp`, `coupling.cpp` | First-emission rates and the shared coupling, loaded from Python with ctypes |
| `libalpha_freeze.so` | `alpha_freeze.cpp` | Coupling freeze linked into every program above |

`event_evolution/kernels/CMakeLists.txt` builds the coordinate and H
projection kernels separately (step 1 above).
Their sources are `src/coordinate_kernel.cpp` and `src/projection_kernel.cpp`.
Executable names and shared-library names are unchanged.

The 12 headers under `include/` group related definitions:

| Header | Contents |
| --- | --- |
| `event.hpp`, `event_io.hpp` | Event records, kinematics, shower geometry callbacks and table serialization |
| `parameters.hpp`, `coupling.hpp`, `precision.hpp` | Runtime parameters, shared coupling and multiprecision arithmetic |
| `joint_shower.hpp` | Native FSR cutoff setting and numerical four-momentum closure; `ProjectionRefused` marks a candidate outside the closure support |
| `pb_shower.hpp` | Uniform azimuthal proposal, logarithmic evolution clock and shower interface |
| `pb_density.hpp` | Target densities and their proposal bounds |
| `pb_recoil.hpp` | `PhysicalBudget` (hard-descendant recoil and beam budget), recoil support and certified recoil and scale bounds |
| `pb_resume.hpp`, `pb_boundary.hpp` | Retained histories and boundary completion |
| `coordinate_kernel.hpp` | Standalone coordinate integrand |

`joint_shower.cpp` contains the hard ISR implementation next to the hook it
uses. The five vendored PYTHIA files remain under `pythia8318/`.
There are 30 files under `event_evolution/`: 11 sources, 12 headers,
two CMake files and five vendored files.

## Run folder

| Path | Written by | Contents |
| --- | --- | --- |
| `CONFIG.json`, `PLAN.json`, `PREPARED.json` | `prepare` | Validated configuration, program paths and settings, shard count |
| `input_tables/` | `prepare` | Pinned copy of the hard tables |
| `build/`, `build_0.log`, `build_1.log` | `prepare` | C++ programs and their build logs |
| `native_parameters.tsv`, `FRAGMENTATION.cmnd` | `prepare` | Parameters read by the C++ programs |
| `DRAWS.json`, `draw_shards/NNNN.json` | `prepare` | All hard draws and their assignment to shards |
| `events/NNNN.jsonl`, `NNNN.done.json`, `NNNN.lock` | `events` | One journal row per finished draw, shard completion, lock |
| `failures/NNNN/` | `events` | Archived work folder and traceback of each failed draw |
| `counterterms/NNNN.json` | `counterterms` | Histogram of one counterterm replicate |
| `analysis/` | `analyze` | `RESULT.json`, CSV tables and plots |

Each draw is processed in a temporary folder (under `SLURM_TMPDIR` when set),
which is archived only if the draw fails.
