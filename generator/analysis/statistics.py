"""Combine signed contributions and estimate uncertainties."""

import math
import mpmath as mp
import numpy as np

mp.mp.dps = 110

Z95 = 1.959963984540054  # two-sided 95% quantile of the standard normal
PAIR_WIDTH = math.pi / 12  # width of each of the 24 delta-phi pair bins
PAIRS = slice(3, 27)  # columns of the pair bins in fields()


def fields(measurement):
    return (
        ["trigger", "associate", "pairs"]
        + [f"pair_{j:02}" for j in range(24)]
        + [f"pt_{j:02}" for j in range(len(measurement["single_pt_edges_GeV"]) - 1)]
        + [f"eta_{j:02}" for j in range(len(measurement["eta_edges"]) - 1)]
        + ["flow_" + k for k in ["single_pt_under", "single_pt_over", "eta_under", "eta_over"]]
    )


def count_vector(counts):
    return [
        counts["triggers"],
        counts["associates"],
        counts["pairs"],
        *counts["bins15"],
        *counts["single_pt"],
        *counts["single_eta"],
    ] + [
        counts.get("flow", {}).get(k, 0)
        for k in ["single_pt_under", "single_pt_over", "eta_under", "eta_over"]
    ]


def stratified_covariance(rows, keys):
    rows = np.asarray(rows, dtype=float)
    cov = np.zeros((rows.shape[1], rows.shape[1]))
    for key in sorted(set(keys)):
        selected = rows[[k == key for k in keys]]
        n = len(selected)
        assert n >= 2, "At least two independent draws per flavour/category are needed"
        centered = selected - selected.mean(axis=0)
        cov += n / (n - 1) * centered.T @ centered
    return cov


def fieller(T, P, vtt, vpp, vtp, z=Z95):
    A = T * T - z * z * vtt
    B = -2 * T * P + 2 * z * z * vtp
    C = P * P - z * z * vpp
    D = B * B - 4 * A * C
    scale = max(abs(A), abs(B), abs(C), 1e-300)
    tol = 128 * np.finfo(float).eps * scale
    if abs(A) <= tol:
        if abs(B) <= tol:
            return dict(kind="all_real" if C <= tol else "empty")
        root = -C / B
        return dict(kind="left_unbounded" if B > 0 else "right_unbounded", endpoint=root)
    if D < 0:
        if D > -128 * np.finfo(float).eps * max(B * B, abs(4 * A * C), 1e-300):
            D = 0
        else:
            return dict(kind="all_real" if A < 0 else "empty")
    lo, hi = sorted([(-B - math.sqrt(D)) / (2 * A), (-B + math.sqrt(D)) / (2 * A)])
    return dict(kind="bounded" if A > 0 else "disjoint_unbounded", lo=lo, hi=hi)


def ratio_numerical_bounds(T, P, rT, rP, width):
    """Finite numerical interval, including the uncertain denominator exactly."""
    with mp.workdps(110):
        t, p, dt, dp, w = map(mp.mpf, [T, P, rT, rP, width])
        assert dt >= 0 and dp >= 0 and w > 0
        if abs(t) <= dt:
            return None, dict(kind="unbounded_numerical_denominator")
        corners = [(p + s * dp) / (t + u * dt) / w for s in [-1, 1] for u in [-1, 1]]
        low = math.nextafter(float(min(corners)), -math.inf)
        high = math.nextafter(float(max(corners)), math.inf)
        central = float(p / t / w)
        radius = math.nextafter(max(abs(low - central), abs(high - central)), math.inf)
        return radius, dict(kind="bounded", lo=low, hi=high)
