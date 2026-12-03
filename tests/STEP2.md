# Step 2: split `generator/io/requests.py`

This records the layout at step 2. The later consolidation puts request
calculations in `generator/events/partons.py`, matching execution in
`generator/events/matching.py` and shower execution in
`generator/events/shower.py`. See [ORGANIZATION.md](../ORGANIZATION.md).

`generator/io/requests.py` imported `matching/hard_recoil.py` and
`matching/real_counter.py`, and both imported helpers back from it. The file is
now three modules:

| Module | Contents | Imports from `matching` |
| --- | --- | --- |
| `io/prepared.py` | `term`, `born_from_state`, `physical_row`, `prepared_gluon`, `h_classes`, `prepared_H`, `real_point`, `hard_requests`, `quark_input` | none |
| `io/requests.py` | `requests`, `save`, `read`; forms requests from the table result and the counter values it is given, and starts no native program | `real_counter.local_region` inside `requests` |
| `io/responses.py` | `local_counters`, `rate_provider`, `run_response`, `accepted_pair`, `first_target_fsr_check`; runs every native program | `first_rates`, `hard_recoil`; `real_counter`, `real_kinematics` inside functions |

`pipeline.point()` evaluates the hard table, calls `local_counters()`, which runs
the `native_if` ISR and FSR inverse counters only for a real-emission draw with
a table result inside `local_region`, and passes both results to `requests()`.
`requests()` raises an error if counter values are missing inside that region or
given outside it.

`hard_recoil.py` and `real_counter.py` now import from `io/prepared.py`;
`outside.py`, `pipeline.py` and `make_native_inputs.py` import from the module
that now holds each name. The counter code moved from `requests()` into
`local_counters()` unchanged.

Checks, run with the dependencies of `pyproject.toml`:

| Check | Criterion | Result |
| --- | --- | --- |
| `import_graph.py` | the `io.requests`, `hard_recoil`, `real_counter` cycle gone, no new cycle | 4 cycle groups, the other 4 of `import_cycles_before.json` |
| `unittest discover -s tests` | 13 tests pass | 13 pass |

No C++ source changed, so the native recording of step 1 is unaffected.
