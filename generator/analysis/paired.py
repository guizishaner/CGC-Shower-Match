"""Reduce the two complete schedules to signed spectra and paired peak differences."""

from collections import Counter
import math
from pathlib import Path

import numpy as np

from generator.analysis.ledger import fields, fieller, ratio_numerical_bounds, stratified_covariance
from generator.io.events import read, save

def hard_rows(run, plan, draws):
    """Yield each completed hard draw once, with its verified bank index."""
    from generator.campaign import completed_rows

    seen = np.zeros(len(draws), dtype=bool)
    folder = run / "events"
    for lane in range(plan["lanes"]):
        done = read(folder / f"{lane:04}.done.json")
        journal = folder / f"{lane:04}.jsonl"
        if not journal.is_file():
            raise FileNotFoundError(journal)
        rows = completed_rows(journal)
        if done["shard"] != lane or len(rows) != done["draws"]:
            raise ValueError("Incomplete published event shard")
        for index, row in rows.items():
            if not 0 <= index < len(draws) or seen[index] or row["key"] != draws[index]["key"]:
                raise ValueError("Missing, duplicate or mismatched original event")
            seen[index] = True
            yield index, row
    if not seen.all():
        raise ValueError("Incomplete original hard draw bank")


def draw_strata(sampling, draws):
    limits = sampling.get("hard_pt_GeV")
    split_gluon = sampling.get("h_pt_GeV", limits) != limits
    return [(d.get("strip", d["category"]), d["pdg"],
             int(split_gluon and d["category"] == "B" and d["index"] % 8 == 0)) for d in draws]


def spectrum(run):
    config = read(run / "CONFIG.json")
    measurement = config["measurement"]
    names = fields(measurement)
    plan = read(run / "PREPARED.json")
    draws = read(run / "DRAWS.json")
    hard_count = len(draws)
    repeats = config["sampling"].get("counterterm", {}).get("replicates", 0)
    extent = hard_count + repeats
    dim = len(names)
    values = np.empty((extent, dim))
    errors = np.empty_like(values)
    components = {name: np.empty_like(values) for name in ("Sq", "Sg", "H")}
    stats = Counter()
    missing_radius = np.zeros(dim)
    closure = shell = 0.0
    for index, row in hard_rows(run, plan, draws):
        values[index], errors[index] = row["values"], row["errors"]
        for key, data in components.items():
            data[index] = row["components"][key]
        stats.update(row["stats"])
        stats["support_zero_draws"] += row["support_zero"]
        missing_radius += row["missing_response_radius"]
        closure = max(closure, row["closure"])
        shell = max(shell, row["shell"])
    strata = draw_strata(config["sampling"], draws)
    for repeat in range(repeats):
        row = read(run / "counterterms" / f"{repeat:04}.json")
        index = hard_count + repeat
        values[index], errors[index] = np.asarray(row["values"]) / repeats, np.asarray(row["errors"]) / repeats
        missing_radius += np.asarray(row["missing"]) / repeats
        errors[index] += np.asarray(row["missing"]) / repeats
        components["Sq"][index] = components["Sg"][index] = 0
        components["H"][index] = values[index]
        strata.append(("out_of_window", 0, 0))
        stats["out_of_window_proposals"] += row["proposals"]
        stats["out_of_window_responses"] += row["responses"]
    if not np.isfinite(values).all() or not np.isfinite(errors).all():
        raise ValueError("The production sample is incomplete")
    expected = Counter(B=config["sampling"]["s_events"],
                       H=config["sampling"]["total_events"] - config["sampling"]["s_events"])
    if Counter(d["category"] for d in draws) != expected:
        raise ValueError("The hard draw counts differ from the requested S and H totals")
    summed = np.array([math.fsum(col) for col in values.T])
    radii = np.array([math.fsum(col) for col in errors.T])
    covariance = stratified_covariance(values, strata)
    se = np.sqrt(np.maximum(0, np.diag(covariance)))
    sector_results = {}
    width = math.pi / 12
    trigger = summed[0]
    if not trigger:
        raise ArithmeticError("The signed trigger total is zero")
    for sector, columns in [*components.items(), ("S", components["Sq"] + components["Sg"])]:
        sums = np.asarray([math.fsum(col) for col in columns.T])
        ratio = sums[3:27] / trigger
        influence = (columns[:, 3:27] - values[:, :1] * ratio) / (trigger * width)
        sector_results[sector] = dict(
            values=sums.tolist(),
            stat_errors=np.sqrt(np.maximum(0, np.diag(stratified_covariance(columns, strata)))).tolist(),
            CP=(ratio / width).tolist(),
            CP_stat=np.sqrt(np.maximum(0, np.diag(stratified_covariance(influence, strata)))).tolist(),
        )
    trigger_se = se[0]
    trigger_error = radii[0]
    angular_width = width
    cp = []
    cp_error = []
    cp_radii = []
    cp_fieller = []
    cp_intervals = []
    for k in range(3, 27):
        p = summed[k]
        ratio = p / trigger
        var = covariance[k, k] - 2 * ratio * covariance[k, 0] + ratio * ratio * covariance[0, 0]
        cp.append(ratio / angular_width)
        cp_error.append(math.sqrt(max(0, var)) / (abs(trigger) * angular_width))
        radius, interval = ratio_numerical_bounds(trigger, p, trigger_error, radii[k], angular_width)
        cp_radii.append(radius)
        cp_intervals.append(interval)
        bounds = fieller(trigger, p, covariance[0, 0], covariance[k, k], covariance[0, k])
        cp_fieller.append({name: val / angular_width if name != "kind" else val for name, val in bounds.items()})
    summary = dict(
        hard_draws=hard_count, category_draws=dict(expected), **stats, complete_S_plus_H=True,
        negative_weights_kept=True, max_final_closure=closure, max_final_shell=shell,
        trigger=float(trigger), trigger_stat=float(trigger_se), trigger_numerical=float(trigger_error),
        trigger_resolved_positive_95=bool(trigger > 1.959963984540054 * trigger_se + trigger_error),
        trigger_numerically_resolved=bool(abs(trigger) > trigger_error),
    )
    result = dict(
        summary=summary, measurement=measurement, fields=names, values=summed.tolist(), stat_errors=se.tolist(),
        numerical_radii=radii.tolist(), missing_response_radius=missing_radius.tolist(),
        covariance=covariance.tolist(), physics_sectors=sector_results,
        CP=cp, CP_stat=cp_error, CP_numerical=cp_radii, CP_Fieller95=cp_fieller,
        CP_numerical_interval=cp_intervals,
    )
    output = run / "analysis"
    np.testing.assert_allclose(np.asarray(sector_results["S"]["CP"]) + sector_results["H"]["CP"], cp,
                               rtol=2e-10, atol=2e-11)
    save(output / "RESULT.json", result)
    return dict(values=values, sums=summed, radii=radii, result=result, strata=strata, config=config,
                draw_fingerprint=plan["common_kinematics_sha256"], components=components)


def window(samples, indices, coefficients):
    """Use paired hard-draw influence rows for the difference of two trigger ratios."""
    width = math.pi / 12
    values = []
    bounds = []
    influence = []
    for sample in samples:
        rows = sample["values"]
        sums = sample["sums"]
        errors = sample["radii"]
        t = sums[0]
        p = float(sums[indices] @ coefficients)
        r = p / t
        values.append(r / width)
        bound, _ = ratio_numerical_bounds(t, p, errors[0], errors[indices] @ abs(coefficients), width)
        bounds.append(bound)
        influence.append(((rows[:, indices] @ coefficients) - r * rows[:, 0]) / (t * width))
    keys = samples[0]["strata"]
    pair = np.column_stack(influence)
    c = stratified_covariance(pair, keys)
    d = values[0] - values[1]
    se = math.sqrt(max(0, c[0, 0] + c[1, 1] - 2 * c[0, 1]))
    return dict(values=values, statistical_SE=np.sqrt(np.maximum(0, np.diag(c))).tolist(),
                numerical_radius=bounds, difference=d, paired_statistical_SE=se,
                difference_MC95=[d - 1.959963984540054 * se, d + 1.959963984540054 * se])


def analyze(run):
    """Create complete signed spectra for an individual run."""
    from .compare import plot_components
    from .plotting import plot

    run = Path(run).resolve()
    sample = spectrum(run)
    output = run / "analysis"
    plot(output, sample["result"], sample["config"])
    plot_components(output, [(sample["config"], sample["result"])])
    return sample["result"]


def peak_sample(run, config, result, plan, indices):
    """Load the five measured yields needed for a paired peak comparison."""
    from hashlib import sha256
    import json

    with (run / "DRAWS.json").open("rb") as stream:
        payload = stream.read()
    if sha256(payload).hexdigest() != plan["common_kinematics_sha256"]:
        raise ValueError(f"The draw bank in {run} differs from its preparation receipt")
    draws = json.loads(payload)
    del payload
    n = len(draws)
    if n != result["summary"]["hard_draws"]:
        raise ValueError(f"The draw bank size in {run} differs from its analysis")
    sampling = config["sampling"]
    strata = draw_strata(sampling, draws)
    repeats = sampling.get("counterterm", {}).get("replicates", 0)
    rows = np.empty((n + repeats, len(indices)))
    for index, row in hard_rows(run, plan, draws):
        rows[index] = [row["values"][i] for i in indices]
    for index in range(repeats):
        row = read(run / "counterterms" / f"{index:04}.json")
        rows[n + index] = np.asarray(row["values"])[indices] / repeats
        strata.append(("out_of_window", 0, 0))
    sums = np.asarray(result["values"])[indices]
    if not np.array_equal([math.fsum(col) for col in rows.T], sums):
        raise ValueError(f"The event ledger in {run} differs from the saved spectrum")
    return dict(values=rows, sums=sums, radii=np.asarray(result["numerical_radii"])[indices], strata=strata)


def peak_summary(sample_data):
    """Compute peak differences when the original hard draws can be paired."""
    widths = [config["target"]["gbw"]["Q0_sq_GeV2"] for _, config, _ in sample_data]
    edges = sample_data[0][2]["measurement"]["delta_phi_edges_degrees"]
    centers = (np.asarray(edges[:-1]) + edges[1:]) / 2
    summary = dict(Q0_sq_GeV2=widths, delta_phi_bin_width_deg=15, bin_centers_deg=centers.tolist(),
                   samples=[result["summary"] for _, _, result in sample_data], paired_available=False)
    if 0 not in centers or 180 not in centers:
        return dict(summary, reason="The recorded angular bins do not center zero and pi.")
    near = 3 + centers.tolist().index(0)
    away = 3 + centers.tolist().index(180)
    indices = [0, near, away - 1, away, away + 1]
    try:
        plans = [read(run / "PREPARED.json") for run, _, _ in sample_data]
        fingerprints = [plan.get("common_kinematics_sha256") for plan in plans]
        if not fingerprints[0] or fingerprints[0] != fingerprints[1]:
            return dict(summary, reason="The two draw banks have missing or different fingerprints.")
        samples = [peak_sample(*data, plan, indices) for data, plan in zip(sample_data, plans)]
    except FileNotFoundError as exc:
        return dict(summary, reason=f"Original draw records are unavailable: {exc.filename or exc.args[0]}")
    if samples[0]["strata"] != samples[1]["strata"]:
        return dict(summary, reason="The two draw banks have different sampling strata.")
    peaks = []
    for _, config, result in sample_data:
        area = config["target"]["S_perp_mb"]
        values = result["values"]
        peaks.append(dict(
            trigger_missing_response_bound_mb=area * result["missing_response_radius"][0],
            pi_pairs_missing_response_bound_mb=area * result["missing_response_radius"][away],
            trigger_mb=area * values[0], trigger_SE_mb=area * result["stat_errors"][0],
            pairs_at_pi_mb=area * values[away], pairs_at_pi_SE_mb=area * result["stat_errors"][away],
            pairs_at_pi_by_channel_mb={
                sector: dict(value=area * data["values"][away], SE=area * data["stat_errors"][away])
                for sector, data in result.get("physics_sectors", {}).items() if sector in ("Sq", "Sg", "H")
            },
        ))
    return dict(summary, paired_available=True, away_side_cross_sections=peaks,
                CP_at_0=window(samples, [1], np.array([1.])), CP_at_pi=window(samples, [3], np.array([1.])),
                CP_mean_within_pi_pm15=window(samples, [2, 3, 4], np.array([.25, .5, .25])),
                CP_pi_minus_neighbour_average=window(samples, [2, 3, 4], np.array([-.5, 1., -.5])),
                comparison_error="Paired, stratified original draws, with trigger covariance; first width minus second.")


def summarize(root):
    """Compare a campaign whose two run directories share a parent."""
    from .compare import compare

    root = Path(root)
    paths = sorted(p.parent for p in root.glob("*/CONFIG.json"))
    if len(paths) != 2:
        raise ValueError("Choose two run directories explicitly with the compare command")
    for run in paths:
        if not (run / "analysis" / "RESULT.json").is_file():
            analyze(run)
    compare(*paths, root / "comparison")


if __name__ == "__main__":
    import sys

    summarize(Path(sys.argv[1]))
