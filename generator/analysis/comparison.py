"""Compare target profiles and summarize paired measurements."""

import matplotlib.pyplot as plt
import numpy as np
import warnings
from pathlib import Path

from generator.analysis.observables import valid_angular_bins
from generator.analysis.plots import csvfile, hist, plot_components, savefig, single_density
from generator.analysis.spectra import analyze, peak_summary
from generator.files import read as events_read, save as events_save
from generator.hard.models import width_parameters

def load_spectrum(run):
    run = Path(run)
    config = events_read(run / "CONFIG.json")
    config["target"]["gbw"] = width_parameters(config["target"]["gbw"])
    result = events_read(run / "analysis" / "RESULT.json")
    measurement = result["measurement"]
    summary = result["summary"]
    if not (summary["complete_S_plus_H"] and summary["negative_weights_kept"]):
        raise ValueError(f"Incomplete signed S+H sample: {run}")
    if measurement != config["measurement"] or (
        summary["hard_draws"] != config["sampling"]["total_events"]
    ):
        raise ValueError(f"Analysis and run configuration disagree: {run}")
    if not valid_angular_bins(measurement["delta_phi_edges_degrees"]):
        raise ValueError("The comparison requires the full 24 angular bins of width 15 degrees")
    pt, _, _ = single_density(
        result, "pt", measurement["single_pt_edges_GeV"], config["target"]["S_perp_mb"],
        measurement["eta"][1] - measurement["eta"][0],
    )
    cp = dict(
        edges=np.radians(measurement["delta_phi_edges_degrees"]),
        y=np.asarray(result["CP"], dtype=float),
        err=np.asarray(result["CP_stat"], dtype=float),
        num=np.asarray(result["CP_numerical"], dtype=float),
    )
    return config, result, (pt, cp)


def comparison_settings(config):
    # Run locations and scheduler resources do not enter the spectrum.
    settings = {key: value for key, value in config.items() if key != "server"}
    settings["run"] = {k: v for k, v in config["run"].items()
                       if k not in ("name", "output_root", "kernel_cache")}
    settings["inputs"] = config["inputs"].copy()
    settings["inputs"].pop("pdf_data_path", None)
    settings["target"] = config["target"].copy()
    settings["target"]["gbw"] = config["target"]["gbw"].copy()
    del settings["target"]["gbw"]["Q0_sq_GeV2"]
    return settings


def compare(first_run, second_run, output):
    samples = sorted(
        ((Path(run), *load_spectrum(run)) for run in (first_run, second_run)),
        key=lambda item: item[1]["target"]["gbw"]["Q0_sq_GeV2"],
    )
    first, second = (comparison_settings(config) for _, config, _, _ in samples)
    differences = [key for key in first.keys() | second.keys() if first.get(key) != second.get(key)]
    if differences:
        raise ValueError("Additional configuration differences in " + ", ".join(sorted(differences)))
    config = samples[0][1]
    widths = [c["target"]["gbw"]["Q0_sq_GeV2"] for _, c, _, _ in samples]
    if widths[0] == widths[1]:
        raise ValueError("Choose two different Q0_sq_GeV2 values")

    paired = peak_summary([(path, c, result) for path, c, result, _ in samples])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    tables = [[], []]
    styles = [("#2166ac", "-", 0.0), ("#be452e", "--", 0.0)]
    for sample, (color, style, offset) in zip(samples, styles):
        _, run_config, _, observables = sample
        width = run_config["target"]["gbw"]["Q0_sq_GeV2"]
        for ax, data, rows in zip(axes, observables, tables):
            edges = data["edges"]
            hist(
                ax, **data, label=rf"$Q_0^2={width:g}\,\mathrm{{GeV}}^2$", color=color, linestyle=style,
                offset=offset, band_color=color, band_label=None, zero_line=False,
            )
            ax.set_xlim(edges[0], edges[-1])
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                row = dict(Q0_sq_GeV2=width, low=lo, high=hi)
                for column, series in (
                    ("value", "y"), ("statistical_SE", "err"), ("numerical_radius", "num")
                ):
                    value = data[series][i]
                    row[column] = value if np.isfinite(value) else None
                rows.append(row)
    singles = np.concatenate([observables[0]["y"] for _, _, _, observables in samples])
    if np.all(singles > 0):
        axes[0].set_yscale("log")
    else:
        axes[0].set_yscale("symlog", linthresh=max(np.max(np.abs(singles)) * .01, 1.e-12))
        axes[0].axhline(0, color=".5", lw=.7)
    axes[0].set(xlabel=r"$p_{T,h}$ [GeV]", ylabel=r"$d^2\sigma/(dp_{T,h}\,d\eta)$ [mb/GeV]",
                title="Forward charged hadrons")
    axes[1].axhline(0, color=".5", lw=.7)
    axes[1].axvline(np.pi, color=".45", lw=.8, linestyle=":")
    axes[1].set_xticks(np.arange(-1, 4) * np.pi / 2,
                       [r"$-\pi/2$", "$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"])
    axes[1].set(xlabel=r"$\Delta\phi$ [rad]", ylabel=r"$CP$ [rad$^{-1}$]",
                title="Dihadron correlation in 15° bins")
    for ax in axes:
        ax.legend(frameon=False)
    energy = config["collision"]["sqrt_s_GeV"] / 1000
    title = rf"Matched $S+H$ with target recoil at $\sqrt{{s}}={energy:g}$ TeV"
    if config["target"]["model"] == "MGBW":
        title += " · MGBW"
    fig.suptitle(title)
    cuts = config["measurement"]
    eta_lo, eta_hi = cuts["eta"]
    tr_lo, tr_hi = cuts["trigger_pt"]
    as_lo, as_hi = cuts["associate_pt"]
    s_count = config["sampling"]["s_events"]
    h_count = config["sampling"]["total_events"] - s_count
    mu0, q_stop = config["hard"]["mu0_GeV"], config["scales"]["Q_stop_I_GeV"]
    note = (rf"${eta_lo:g}<\eta<{eta_hi:g}$, trigger {tr_lo:g}–{tr_hi:g} GeV, "
            f"associate {as_lo:g}–{as_hi:g} GeV · {s_count:,} S and {h_count:,} H draws per curve"
            "\n" rf"$\mu_0={mu0:g}$ GeV, $Q_{{\mathrm{{stop,I}}}}={q_stop:g}$ GeV"
            " · Bars give one statistical standard error. Shading gives numerical bounds.")
    unresolved = [
        f"Q0²={width:g} GeV²" for width, (_, _, result, _) in zip(widths, samples)
        if not (result["summary"]["trigger_resolved_positive_95"] and result["summary"]["trigger_numerically_resolved"])
    ]
    if unresolved:
        note += "\nCP has an unresolved trigger denominator for " + ", ".join(unresolved)
    fig.supxlabel(note, fontsize=9)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    savefig(fig, output / "spectra_comparison.png")
    csvfile(output / "single_hadron_pt_comparison.csv", tables[0])
    csvfile(output / "dihadron_CP_15deg_comparison.csv", tables[1])
    paired["sector_plot_available"] = plot_components(output, [(c, result) for _, c, result, _ in samples])
    events_save(output / "SUMMARY.json", paired)
    if not paired["paired_available"]:
        warnings.warn("Paired peak errors are unavailable. " + paired["reason"], stacklevel=2)


def summarize(root):
    """Compare a campaign whose two run directories share a parent."""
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
