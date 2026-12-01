"""Charged-hadron measurements from final particle records."""

from pathlib import Path
from bisect import bisect_right
import csv
import math


def table(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def kv(path):
    with Path(path).open() as stream:
        return dict(csv.reader(stream, delimiter="\t"))


def valid_angular_bins(edges):
    return (len(edges) == 25 and edges[0] in (-97.5, -90)
            and all(hi - lo == 15 for lo, hi in zip(edges, edges[1:])))


def counts(rows, measurement):
    eta_lo, eta_hi = measurement["eta"]
    pt_edges = measurement["single_pt_edges_GeV"]
    eta_edges = measurement["eta_edges"]
    spectrum = [0] * (len(pt_edges) - 1)
    eta_spectrum = [0] * (len(eta_edges) - 1)
    triggers = []
    associates = []
    edges = measurement["delta_phi_edges_degrees"]
    phi_start = math.radians(edges[0])
    bin_width = math.radians(edges[1] - edges[0])
    angles = [0] * (len(edges) - 1)
    under_over = dict(single_pt_under=0, single_pt_over=0, eta_under=0, eta_over=0)
    tlo, thi = measurement["trigger_pt"]
    alo, ahi = measurement["associate_pt"]
    elo, ehi = measurement["eta_spectrum_pt_GeV"]
    for row in rows:
        if row["final"] != "1" or row["hadron"] != "1" or int(row["charge3"]) == 0:
            continue
        pt = math.hypot(float(row["px"]), float(row["py"]))
        if pt == 0:
            continue
        eta = math.asinh(float(row["pz"]) / pt)
        phi = math.atan2(float(row["py"]), float(row["px"]))
        if elo < pt < ehi:
            b = bisect_right(eta_edges, eta) - 1
            if b < 0:
                under_over["eta_under"] += 1
            elif b >= len(eta_spectrum):
                under_over["eta_over"] += 1
            else:
                eta_spectrum[b] += 1
        if not eta_lo < eta < eta_hi:
            continue
        b = bisect_right(pt_edges, pt) - 1
        if b < 0:
            under_over["single_pt_under"] += 1
        elif b >= len(spectrum):
            under_over["single_pt_over"] += 1
        else:
            spectrum[b] += 1
        if tlo <= pt < thi:
            triggers.append((row["index"], phi))
        if alo < pt < ahi:
            associates.append((row["index"], phi))
    for i, t in triggers:
        for j, a in associates:
            if i == j:
                continue
            angle = (a - t - phi_start) % math.tau
            angles[int(angle / bin_width) % len(angles)] += 1
    return dict(
        triggers=len(triggers),
        associates=len(associates),
        pairs=sum(angles),
        bins15=angles,
        single_pt=spectrum,
        single_eta=eta_spectrum,
        flow=under_over,
    )


def read_fragment(folder, measurement):
    folder = Path(folder)
    measured = counts(table(folder / "full_event.tsv"), measurement)
    summary = kv(folder / "summary.tsv")
    if summary["raw_gate_passed"] == "0":
        if counts(table(folder / "full_event_RAW.tsv"), measurement) != measured:
            raise RuntimeError("Numerical reconstruction changed a measured bin")
    physical = {name: summary[name] for name in ["closure", "shell", "charge3", "baryon3"]}
    numerical = {
        "raw_gate_passed": summary["raw_gate_passed"],
        "correction_GeV": summary["roundoff_max_GeV"],
        "retries": int(summary.get("native_numerical_retries", "0")),
    }
    return measured, physical, numerical
