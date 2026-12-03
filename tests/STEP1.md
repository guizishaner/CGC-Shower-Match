# Step 1 results

Stopped after tests and original-output recordings, at the user's request.
Only `tests/` was added; production sources and configuration files are unchanged.

| Check | Result | Criterion |
| --- | --- | --- |
| Python tests | 13 passed | Every test passes |
| Seed intersections | 2,000 pairs, checked in both argument orders | Equality with explicit seed-set intersections |
| Configuration | 2 presets accepted; 8 invalid variants rejected | Existing validation behavior |
| Signed responses | Net weights 3, 6, 9 after cancellation at magnitude $10^{80}$ | Exact expected normalized values |
| Journal recovery | Partial final line removed only during recovery | Complete records retained; malformed complete and duplicate records rejected |
| Table lookups | 18 S lookups and 3 H geometry points match the recording | Exact recorded values, plus analytic-function comparison at relative tolerance `5e-14` |
| Native programs | All 3 compile with PYTHIA 8.318 | Successful CMake build |
| Native comparisons | 14 cases match their original recordings | Identical return codes and normalized output-file SHA-256 hashes |
| Successful native cases | 13 return 0; maximum closure `1.4582033756270712e-17`, maximum shell residual `3.8925069978683197e-16`; all colours closed | Both residuals at most `1e-12`; colour check 1 |
| Boundary rejection | 1 case returns 3 with `PB_BOUNDARY_NOT_APPLICABLE` | Same rejection and certificate files as the recording |
| Python imports | 67 modules; 5 groups containing cycles | Recorded for comparison during later cleanup |

The native cases use seeds 12345 and 54321 in `zero`, `one` and `full` modes for
`pb_recoil` and `pb_resume`. Seed 54321 supplies an accepted-emission trace for
the restart checks of `pb_resume` and `pb_boundary`.

Successful `pb_boundary` completion remains untested. An additional search over
60 synthetic candidates did not find a successful completion; the search script
and local inputs/results are retained under `tests/find_boundary_input.py` and
`tests/build/boundary_search_x01/`. No boundary calculation was changed. Before
consolidating code used by successful boundary completion, add a known working
input and its verified native trace.

The table checks use analytic synthetic tables, not an existing production table
bundle. They establish table-reader and interpolation behavior; they do not
validate the physical hard coefficients.

See [README.md](README.md) for commands. The original values are stored in
`python_baseline.json` and `native_baseline.json`; native source, input and binary
hashes are stored in `native_provenance.json`. The final native comparison wrote
its output files and `results.json` to `tests/build/native_after_5vbxytks/`.
