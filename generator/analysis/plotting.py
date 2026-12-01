"""Scientific binned spectra; no area-one CP rescaling or sign clipping."""

from pathlib import Path
import csv
import json
import math
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.labelsize": 12,
        "figure.dpi": 140,
        "savefig.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
    }
)


def savefig(fig, path):
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def hist(ax, edges, y, err, num, label="S + H", color="#1565a7", linestyle="-",
         offset=0.0, band_color="#ef8a17", band_label="Numerical radius", zero_line=True):
    centers = (np.array(edges[1:]) + np.array(edges[:-1])) / 2
    ax.stairs(y, edges, color=color, lw=1.7, linestyle=linestyle, label=label, baseline=None)
    ax.errorbar(centers + offset * np.diff(edges), y, yerr=err, fmt="o", ms=3,
                color=color, elinewidth=0.9, capsize=2)
    if np.any(np.array(num) > 0):
        ax.stairs(
            np.array(y) + num,
            edges,
            baseline=np.array(y) - num,
            fill=True,
            color=band_color,
            alpha=0.22,
            linewidth=0,
            label=band_label,
        )
    if zero_line:
        ax.axhline(0, color=".5", lw=0.7)


def csvfile(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def single_density(result, prefix, edges, area, normalizer):
    indices = [result["fields"].index(f"{prefix}_{i:02}") for i in range(len(edges) - 1)]
    scale = area / (np.diff(edges) * normalizer)
    return dict(
        edges=np.asarray(edges),
        y=np.asarray(result["values"])[indices] * scale,
        err=np.asarray(result["stat_errors"])[indices] * scale,
        num=np.asarray(result["numerical_radii"])[indices] * scale,
    ), indices, scale


def plot(folder, result, cfg):
    folder = Path(folder)
    measurement = result["measurement"]
    summary = result["summary"]
    fields = result["fields"]
    values = np.array(result["values"])
    error = np.array(result["stat_errors"])
    radii = np.array(result["numerical_radii"])
    area = float(cfg["target"]["S_perp_mb"])
    notes = f"{summary['hard_draws']:,} independent hard draws; {summary['physical_hadron_records']:,} hadron records"
    notes += f"\n{cfg['collision']['system']}, sqrt(s) = {cfg['collision']['sqrt_s_GeV']/1000:g} TeV"
    if cfg["target"]["model"] == "MGBW":
        notes += " · MGBW"
    notes += rf", $Q_0^2={cfg['target']['gbw']['Q0_sq_GeV2']:g}\,\mathrm{{GeV}}^2$"
    pilot = ""
    eta_width = measurement["eta"][1] - measurement["eta"][0]
    spectra = {}
    for key, edges, normalizer, unit in [
        ("pt", measurement["single_pt_edges_GeV"], eta_width, "mb / GeV"),
        ("eta", measurement["eta_edges"], 1.0, "mb"),
    ]:
        spectra[key], indices, scale = single_density(result, key, edges, area, normalizer)
        rows = []
        for b, j in enumerate(indices):
            rows.append(
                dict(
                    low=edges[b],
                    high=edges[b + 1],
                    value=float(values[j] * scale[b]),
                    statistical_SE=float(error[j] * scale[b]),
                    numerical_radius=float(radii[j] * scale[b]),
                    S=float(result["physics_sectors"]["S"]["values"][j] * scale[b]),
                    S_statistical_SE=float(
                        result["physics_sectors"]["S"]["stat_errors"][j] * scale[b]
                    ),
                    H=float(result["physics_sectors"]["H"]["values"][j] * scale[b]),
                    H_statistical_SE=float(
                        result["physics_sectors"]["H"]["stat_errors"][j] * scale[b]
                    ),
                    unit=unit,
                )
            )
        csvfile(folder / ("single_hadron_" + key + ".csv"), rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), constrained_layout=True)
    d = spectra["pt"]
    hist(axes[0], **d)
    hist(axes[1], **d)
    axes[0].set(
        xlim=(d["edges"][0], d["edges"][-1]),
        xlabel=r"$p_T$ [GeV]",
        ylabel=r"$d^2\sigma^{h^\pm}/(dp_T\,d\eta)$ [mb / GeV]",
        title="Forward charged hadrons",
    )
    axes[1].set(
        xlim=(d["edges"][0], d["edges"][-1]), xlabel=r"$p_T$ [GeV]",
        title="Forward charged hadrons on a signed logarithmic axis"
    )
    lim = max(np.max(np.abs(d["y"])), np.max(d["err"]), 1e-30)
    axes[1].set_yscale("symlog", linthresh=lim / 1000)
    for ax in axes:
        ax.legend(loc="best", fontsize=9)
    fig.suptitle(
        pilot
        + f"New hard + native shower; {measurement['eta'][0]} < eta < {measurement['eta'][1]} (eta averaged)\n"
        + notes,
        fontsize=11,
    )
    savefig(fig, folder / "single_hadron_pt.png")
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    d = spectra["pt"]
    positive = d["y"] > 0
    x = (d["edges"][1:] + d["edges"][:-1]) / 2
    ax.errorbar(x[positive], d["y"][positive], yerr=d["err"][positive], fmt="o", capsize=2)
    ax.set(
        yscale="log",
        xlabel=r"$p_T$ [GeV]",
        ylabel=r"$d^2\sigma/(dp_Td\eta)$ [mb / GeV]",
        title="Positive central values on log scale; full signed spectrum supplied separately",
    )
    savefig(fig, folder / "single_hadron_pt_log.png")
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    hist(ax, **spectra["eta"])
    ax.set(
        xlabel=r"$\eta$",
        ylabel=r"$d\sigma^{h^\pm}/d\eta$ [mb]",
        xlim=(measurement["eta_edges"][0], measurement["eta_edges"][-1]),
        title=pilot
        + f"Charged hadrons; {measurement['eta_spectrum_pt_GeV'][0]} < pT < {measurement['eta_spectrum_pt_GeV'][1]} GeV\n"
        + notes,
    )
    ax.axvspan(*measurement["eta"], color="#dfb36c", alpha=0.15, label="Forward analysis window")
    ax.legend(fontsize=9)
    savefig(fig, folder / "single_hadron_eta.png")
    edges = np.deg2rad(measurement["delta_phi_edges_degrees"])
    width = math.pi / 12
    cp = np.array([np.nan if v is None else v for v in result["CP"]])
    cpe = np.array([np.nan if v is None else v for v in result["CP_stat"]])
    cpn = np.array([0 if v is None else v for v in result["CP_numerical"]])
    ii = [fields.index(f"pair_{j:02}") for j in range(24)]
    pair = values[ii] * area / width
    pe = error[ii] * area / width
    pn = radii[ii] * area / width
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.6), sharex=True, constrained_layout=True)
    hist(axes[0], edges, cp, cpe, cpn)
    hist(axes[1], edges, pair, pe, pn)
    for ax in axes:
        ax.set_xlim(edges[0], edges[-1])
        ax.axvline(0, color=".6", ls=":", lw=0.8)
        ax.axvline(math.pi, color=".6", ls=":", lw=0.8)
        ax.legend(fontsize=9)
    axes[0].set_ylabel(r"$CP(\Delta\phi)$ [rad$^{-1}$]")
    axes[1].set(ylabel=r"$d\sigma_{\rm pair}/d\Delta\phi$ [mb / rad]", xlabel=r"$\Delta\phi$ [rad]")
    axes[1].set_xticks(
        [-math.pi / 2, 0, math.pi / 2, math.pi, 3 * math.pi / 2],
        [r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"],
    )
    message = (
        "Signed trigger denominator resolved at normal-approximation 95% level"
        if summary["trigger_resolved_positive_95"]
        else "TRIGGER DENOMINATOR UNRESOLVED: CP is diagnostic; raw pair yield is provided separately"
    )
    if not summary.get("trigger_numerically_resolved", True):
        message = "NUMERICAL DENOMINATOR INTERVAL INCLUDES ZERO: CP bounds are unbounded; raw pair yield is provided"
    cuts = f"eta: {measurement['eta'][0]}-{measurement['eta'][1]}; trigger pT: {measurement['trigger_pt'][0]}-{measurement['trigger_pt'][1]} GeV; associate pT: {measurement['associate_pt'][0]}-{measurement['associate_pt'][1]} GeV"
    axes[0].set_title(
        pilot + "Complete signed S + H; 15 degree bins; one-standard-error bars\n" + notes,
        fontsize=11,
    )
    fig.supxlabel(
        cuts + "\n" + message,
        fontsize=9,
        color=".25" if summary["trigger_resolved_positive_95"] else "#a32a22",
    )
    savefig(fig, folder / "dihadron_CP_15deg.png")
    cp_rows = []
    for j in range(24):
        cp_rows.append(
            dict(
                phi_low_deg=measurement["delta_phi_edges_degrees"][j],
                phi_high_deg=measurement["delta_phi_edges_degrees"][j + 1],
                CP=result["CP"][j],
                statistical_SE=result["CP_stat"][j],
                numerical_radius=result["CP_numerical"][j],
                Fieller95=json.dumps(result["CP_Fieller95"][j], sort_keys=True),
                pair_density_mb_per_rad=float(pair[j]),
                numerical_interval=json.dumps(result["CP_numerical_interval"][j], sort_keys=True),
                pair_density_statistical_SE=float(pe[j]),
                pair_density_numerical_radius=float(pn[j]),
            )
        )
    csvfile(folder / "dihadron_CP_15deg.csv", cp_rows)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    hist(axes[0], **spectra["pt"])
    axes[0].set(
        xlim=(spectra["pt"]["edges"][0], spectra["pt"]["edges"][-1]),
        xlabel=r"$p_T$ [GeV]",
        ylabel=r"$d^2\sigma/(dp_Td\eta)$ [mb / GeV]",
        title="Forward single hadrons",
    )
    hist(axes[1], **spectra["eta"])
    axes[1].set(
        xlim=(measurement["eta_edges"][0], measurement["eta_edges"][-1]),
        xlabel=r"$\eta$",
        ylabel=r"$d\sigma/d\eta$ [mb]",
        title=f"Single hadrons; {measurement['eta_spectrum_pt_GeV'][0]} < pT < {measurement['eta_spectrum_pt_GeV'][1]} GeV",
    )
    hist(axes[2], edges, cp, cpe, cpn)
    axes[2].set(
        xlim=(edges[0], edges[-1]),
        xlabel=r"$\Delta\phi$ [rad]",
        ylabel=r"$CP$ [rad$^{-1}$]",
        title="Dihadron CP; 15 degree bins",
    )
    axes[2].set_xticks(
        [-math.pi / 2, 0, math.pi / 2, math.pi, 3 * math.pi / 2],
        [r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$"],
    )
    axes[2].axvline(math.pi, color=".6", ls=":", lw=0.8)
    fig.suptitle(pilot + "New hard + native shower: signed S + H\n" + notes, fontsize=12)
    fig.supxlabel(cuts + "\n" + message, fontsize=9)
    savefig(fig, folder / "spectra_overview.png")
    metadata = dict(
        status="PLOTTED_COMPLETE_SIGNED_RESULTS",
        phase="production",
        area_mb=area,
        eta_average_width=eta_width,
        normalization="Area once for cross sections; cancels CP; never area-one-normalized",
        errorbars="One MC standard error grouped by independent original hard draw; numerical radii separate",
        numerical_ratio_bounds="Exact numerator/denominator rectangle, outward rounded; unbounded if denominator includes zero",
        measurement=measurement,
        denominator_resolved_positive_95=summary["trigger_resolved_positive_95"],
        files=[p.name for p in folder.iterdir() if p.suffix in [".png", ".svg", ".csv"]],
    )
    (folder / "PLOTS.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            dict(status=metadata["status"], phase="production", files=len(metadata["files"]))
        )
    )
