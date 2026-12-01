"""Pass momentum tables between the native shower, PB and Lund stages."""

from pathlib import Path
import csv
import json
import subprocess

tab = lambda p: list(csv.DictReader(Path(p).open(), delimiter="\t"))
kv = lambda p: dict(csv.reader(Path(p).open(), delimiter="\t"))

FIELDS = [
    "index",
    "name",
    "pdg",
    "col",
    "acol",
    "E",
    "px",
    "py",
    "pz",
    "m",
    "origin",
    "owner",
    "native_floor",
    "LC_ordering_cap",
    "production_qT",
    "native_origin_upper",
]


def save(p, x):
    Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")


def table(p, rows, fields=None):
    with Path(p).open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=fields or list(rows[0]),
            delimiter="\t",
            lineterminator="\n",
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(rows)


def call(args, log, timeout=600):
    with Path(log).open("x") as f:
        q = subprocess.run(
            list(map(str, args)), stdout=f, stderr=subprocess.STDOUT, timeout=timeout
        )
    if q.returncode:
        raise RuntimeError("Native integration refusal " + str(log))



def call_pb(args, log):
    # Change proposal coordinates at a recorded stopping time. A wall-time
    # timeout never selects a different random history or a no-emission event.
    with Path(log).open("x") as stream:
        process = subprocess.run(
            list(map(str, args)), stdout=stream, stderr=subprocess.STDOUT, timeout=600
        )
    if process.returncode == 0:
        return
    text = Path(log).read_text(errors="replace")
    native = Path(args[0]).parent
    base = Path(args[4])
    if "trial budget" not in text.lower() and "trial limit" not in text.lower():
        raise RuntimeError("Non-budget PB refusal " + str(log))
    trace = base / "PB_trials.tsv"

    def has_emission(path):
        with path.open() as stream:
            return any(
                row["decision"] == "ACCEPT" for row in csv.DictReader(stream, delimiter="\t")
            )

    def boundary(path, name):
        if not has_emission(path):
            return None
        folder = base / name
        folder.mkdir()
        command = [native / "pb_boundary", *args[1:4], folder, args[5], path]
        with (base / (name + ".log")).open("x") as stream:
            process = subprocess.run(
                list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT, timeout=600
            )
        if process.returncode == 3:
            # An unavailable deterministic certificate has consumed no new RNG.
            if (folder / "MP_trials.tsv").exists() or (folder / "MP_rng_before.txt").exists():
                raise RuntimeError("Boundary applicability check advanced the random stream")
            return None
        if process.returncode:
            raise RuntimeError("Exact PB boundary continuation refused; prefix retained")
        return folder

    chosen = boundary(trace, "boundary")
    if chosen is None:
        resumed = base / "resume"
        resumed.mkdir()
        command = [native / "pb_resume", *args[1:4], resumed, args[5], trace]
        with (base / "resume.log").open("x") as stream:
            process = subprocess.run(
                list(map(str, command)), stdout=stream, stderr=subprocess.STDOUT, timeout=600
            )
        if process.returncode == 0:
            chosen = resumed
        else:
            text = (base / "resume.log").read_text(errors="replace")
            if not any(
                marker in text.lower()
                for marker in ["trial budget", "trial limit", "pb_requires_boundary_coordinates"]
            ):
                raise RuntimeError("Non-budget PB resume refusal; all traces retained")
            merged = base / "RETAINED_STOPPING_TRACE.tsv"
            lines = trace.read_text().splitlines()
            more = (resumed / "PB_trials.tsv").read_text().splitlines()
            if lines[0] != more[0]:
                raise RuntimeError("PB trace schemas differ")
            retained = [
                row for row in lines[1:] + more[1:] if "TOTAL_TRIAL_BUDGET_FAILURE" not in row
            ]
            merged.write_text("\n".join([lines[0], *retained]) + "\n")
            chosen = boundary(merged, "boundary_after_resume")
            if chosen is None:
                raise RuntimeError("PB continuation remains unresolved; no event was discarded")
    for name in ["ACTIVE.tsv", "PB_history.tsv", "summary.tsv"]:
        (base / name).symlink_to(chosen / name)
    save(
        base / "CONTINUATION.json",
        dict(
            status="PASS_EXACT_PB_NUMERICAL_CONTINUATION",
            chosen=str(chosen),
            retained_trace=str(trace),
            no_new_hard_draw=True,
            no_forced_no_emission=True,
        ),
    )


def convert_native(input_rows, folder, meta):
    real = [r for r in input_rows if not r["origin"].startswith("remnant_")]
    full = tab(folder / "after.tsv")
    links = {int(r["final"]): r for r in tab(folder / "roots.tsv")}
    out = []
    for r in full:
        if r["final"] != "1":
            continue
        link = links[int(r["index"])]
        if link["kind"] == "input":
            v = dict(real[int(link["input"])])
        else:
            v = dict(
                real[0], name="large_ISR_" + link["root"], origin="large_ISR", owner=link["root"]
            )
        v.update({k: r[k] for k in ["E", "px", "py", "pz", "m", "col", "acol"]})
        v.update(
            index=len(out) + 1,
            pdg=r["id"],
            native_floor=link["floor"],
            native_origin_upper=link["upper"],
            LC_ordering_cap=link["LC_cap"],
        )
        if link["kind"] == "ISR":
            v["production_qT"] = link["birth_qT"]
        out.append(v)
    summary = kv(folder / "summary.tsv")
    assert summary["target_PDF_queries"] == "0"
    cls = (
        int(meta["companion"])
        if summary["initial_active_companion"] == "0"
        else int(summary["final_companion"])
    )
    m = dict(
        meta,
        ancestor=int(summary["ancestor"]),
        incoming_col=int(summary["final_incoming_col"]),
        incoming_acol=int(summary["final_incoming_acol"]),
        companion=cls,
    )
    return out, m, summary

