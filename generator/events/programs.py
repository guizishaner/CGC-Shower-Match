"""Write native inputs and execute shower and fragmentation programs."""

import csv
import json
import math
import subprocess
from decimal import Decimal as D
from pathlib import Path

from generator.analysis.observables import counts, read_fragment
from generator.events.partons import (
    P4,
    assert_strings,
    budget_rows,
    close_beam,
    counts_of_colours,
    lightcone,
    remaining as parton_remaining,
    row as parton_row,
    short_string_bound,
    total,
    totals_gate,
)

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


def run_pb(native, hard_original, prepared, active, meta, folder, plan, seed):
    """Use production PB recoil with two colourless-inclusive momentum budgets."""
    folder.mkdir()
    reserved = active[len(hard_original):] + close_beam(active, meta)
    e, x, y, z = total(reserved)
    hold = parton_row(3, "reserved_fake_momenta", 22, 0, 0, (e, x, y, z),
               (e * e - x * x - y * y - z * z).sqrt())
    hard = [dict(p, recoil_group="hard_descendants") for p in hard_original]
    frozen = hard + [dict(hold, recoil_group="fixed")]
    cols, acols = counts_of_colours(hard)
    ports = (next(iter(set(acols) - set(cols)), 0), next(iter(set(cols) - set(acols)), 0))
    budget = budget_rows(frozen, target_port=ports)
    check_rows = frozen + [dict(r, recoil_group="budget") for r in budget]
    totals_gate(check_rows)
    path = folder / "INPUT.tsv"
    table(path, check_rows, FIELDS + ["recoil_group"])
    pmeta = folder / "PB_META.txt"
    original_meta = prepared["meta"]
    cap = original_meta["cap"]
    pmeta.write_text(" ".join(map(str, ("case", seed + 30, prepared["xA"], *prepared["K"],
                                       cap, cap, original_meta["target_col"], original_meta["target_acol"]))) + "\n")
    pb = folder / "PB"
    pb.mkdir()
    call_pb([native / "pb_recoil", path, pmeta, plan["parameters"], pb, "full"], folder / "PB.log")
    result = tab(pb / "ACTIVE.tsv")
    closure, shell = totals_gate(result)
    moved = [r for r in result if r["origin"] == "hard"]
    radiated = [r for r in result if r["origin"] == "PB_real"]
    if len(moved) != len(hard) or len(radiated) != int(kv(pb / "summary.tsv")["PB_count"]):
        raise ArithmeticError("Incomplete PB momentum ledger")
    delta = [float(n - v) for n, v in zip(total(moved), total(hard))]
    rad = list(map(float, total(radiated)))
    if max(abs(delta[1] + rad[1]), abs(delta[2] + rad[2]), abs(delta[3])) > 1e-9:
        raise ArithmeticError("PB did not transfer exactly its measured common transverse recoil")
    a, b = total(hard), total(moved)
    m2 = lambda v: v[0] ** 2 - sum(p * p for p in v[1:])
    if abs(m2(a) - m2(b)) > D("1e-11") * max(D(1), a[0] ** 2, b[0] ** 2):
        raise ArithmeticError("PB changed the hard-pair invariant mass")
    for target, vector in zip(active, moved):
        target.update({k: vector[k] for k in P4})
    # The PB partons consume beam momentum. The native shower sees only the recoiled pair and fakes.
    return radiated, dict(PB_count=len(radiated), PB_closure=closure, PB_shell=shell,
                          PB_kick_GeV=math.hypot(rad[1], rad[2]))


def shower_inputs(folder, active, meta, radiated, cap, companion):
    folder.mkdir()
    data = folder / "ACTIVE.tsv"
    table(data, active, FIELDS)
    other_p, other_m, other_x, other_y = lightcone(*total(radiated))
    initial_plus = sum((D(str(p["E"])) + D(str(p["pz"])) for p in active if p["origin"] == "hard"), D(0))
    # After H-only PB the same calculation used by production supplies the post-boost x_p.
    if "projectile_plus" in meta:
        initial_plus = D(str(meta["projectile_plus"]))
    closing = close_beam(active, meta)
    parton_remaining(active + closing + radiated)
    state = dict(meta, cap=cap, companion=companion, projectile_plus=initial_plus, kick_x=0, kick_y=0,
                 unobserved_plus=other_p, unobserved_minus=other_m, unobserved_x=other_x, unobserved_y=other_y,
                 endpoint_energy=closing[0]["E"], endpoint_pz=closing[0]["pz"], probe_floor=0.)
    metadata = folder / "META.tsv"
    table(metadata, [state])
    threshold = folder / "PROFILES.tsv"
    table(threshold, [dict(pdg=i, threshold=0.) for i in [21, *range(1, 6), *range(-5, 0)]])
    return data, metadata, threshold, state


def evolve(native, inputs, folder, plan, seed, mode, *, floor=0., force=None):
    folder.mkdir()
    data, meta, threshold, state = inputs
    if floor or force is not None:
        meta = folder / "PROBE_META.tsv"
        table(meta, [dict(state, probe_floor=floor, companion=force if force is not None else state["companion"])])
    env = plan["environment"]
    call([native / "native_if", data, meta, "ORIGINAL_SEED", threshold, folder, seed,
                env["PYTHIA8DATA"], env["LHAPDF_DATA_PATH"], mode, plan["parameters"]], folder / "native.log")
    return kv(folder / "summary.tsv")


def first_step(folder):
    committed = [r for r in tab(folder / "clocks.tsv") if r["committed"] == "1"]
    if not committed:
        return "NONE", 0.
    return committed[0]["family"], float(committed[0]["scale"])


def primordial(native, visible, radiated, folder, plan, seed):
    """Apply a single projectile kick to the physical H shower system."""
    ledger = [dict(p, index=i, origin="fake_budget")
              if p["origin"] in ("beam_recoil", "beam_end", "fake_endpoint") else dict(p, index=i)
              for i, p in enumerate(visible + radiated, 1)]
    event = ledger + budget_rows(ledger)
    totals_gate(event)
    pinput = folder / "PRIMORDIAL_INPUT.tsv"
    table(pinput, event, FIELDS)
    prim = folder / "primordial"
    prim.mkdir()
    xml = plan["environment"]["PYTHIA8DATA"]
    call([native / "endstage", pinput, plan["fragmentation"], prim, seed + 50, xml, "primordial-fake"],
               prim / "native.log")
    boosted = tab(prim / "ACTIVE.tsv")
    totals_gate(boosted)
    roots = [dict(p, origin=root["origin"]) for p, root in zip(boosted[:len(visible)], visible, strict=True)]
    return roots, boosted[len(visible):]


def gluon_fsr(native, visible, folder, plan, seed):
    """Evolve the observed gluon and its descendants on its closed string."""
    folder.mkdir()
    source = folder / "partons.tsv"
    table(source, [dict(p, case="gluon", seed=seed) for p in visible],
                FIELDS + ["case", "seed"])
    call([native / "gluon_fsr", source, plan["parameters"], folder,
                plan["environment"]["PYTHIA8DATA"]], folder / "native.log")
    result, = tab(folder / "summary.tsv")
    count = int(result["accepted_F"])
    return (tab(folder / "gluon.tsv") if count else visible), count


def fragment(native, visible, unobserved, folder, plan, seed, history):
    assert_strings(visible)
    totals_gate(visible + unobserved)
    source = folder / "LUND_INPUT.tsv"
    table(source, visible, FIELDS)
    xml = plan["environment"]["PYTHIA8DATA"]
    records = []
    for rep in range(plan["fragments"]):
        lund = folder / f"fragment_{rep:02}"
        lund.mkdir()
        log = lund / "native.log"
        try:
            call([native / "endstage", source, plan["fragmentation"], lund,
                        seed + 60 + rep, xml, "fragment-fake"], log)
        except RuntimeError:
            if "no 1- or 2-body state found above mass threshold" not in log.read_text(errors="replace"):
                raise
            measurement = plan["measurement"]
            records.append(dict(history=history, rep=rep, counts=counts([], measurement),
                                physical=None, numerical=None, source=None,
                                kind="LUND_THRESHOLD", observable_upper=short_string_bound(visible, measurement)))
            continue
        observed, physical, numerical = read_fragment(lund, plan["measurement"])
        finals = [r for r in tab(lund / "full_event.tsv") if r["final"] == "1"]
        closure, shell = totals_gate(finals + unobserved)
        physical.update(closure=max(float(physical["closure"]), closure),
                        shell=max(float(physical["shell"]), shell))
        if max(physical["closure"], physical["shell"]) > 1e-12:
            raise ArithmeticError("Lund failed the four-vector or mass-shell check")
        records.append(dict(history=history, rep=rep, counts=observed, physical=physical,
                            numerical=numerical, source=str(lund / "full_event.tsv")))
    return records
