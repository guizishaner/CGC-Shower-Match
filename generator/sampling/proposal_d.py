"""Defensive full-domain, joint-grid and large-gap hard proposal D.

All densities include both polar factors and the overall-angle 1/(2pi).
This module has no hard-kernel, PDF, PS, remnant or fragmentation calls.
"""

from pathlib import Path
import json, math
import numpy as np
from scipy.special import logsumexp
from . import geometry as G

from . import proposal_components as L

PRIOR = np.array([0.25, 0.15, 0.30, 0.30])


def _grid_pdf(u, prob):
    prob = np.asarray(prob)
    n, m = prob.shape
    i = np.minimum(n - 1, (np.clip(u[..., 0], 0, 1) * n).astype(int))
    j = np.minimum(m - 1, (np.clip(u[..., 1], 0, 1) * m).astype(int))
    return prob[i, j] * n * m


def _draw_grid(rng, n, prob):
    prob = np.asarray(prob)
    rows, cols = prob.shape
    k = rng.choice(rows * cols, n, p=prob.ravel())
    z = G.open_unit(rng, (n, 2))
    return np.column_stack([(k // cols + z[:, 0]) / rows, (k % cols + z[:, 1]) / cols])


def angle_logs(phi, p, q):
    k1, k2 = L.kappas(p, q)
    return np.stack(
        [
            np.zeros_like(p) - math.log(G.TAU),
            L.vmlog(phi, 0.0, 8.0),
            L.vmlog(phi, math.pi, k1),
            L.vmlog(phi, math.pi, k2),
        ],
        axis=-1,
    )


def angle_draw(rng, p, q, weights):
    n = len(p)
    weights = np.broadcast_to(weights, (n, 4))
    select = (G.open_unit(rng, n)[:, None] >= np.cumsum(weights, axis=-1)).sum(axis=-1)
    assert np.all(select < 4)
    phi = np.empty(n)
    k1, k2 = L.kappas(p, q)
    for j in range(4):
        mask = select == j
        size = int(mask.sum())
        phi[mask] = (
            G.LO + G.TAU * G.open_unit(rng, size)
            if j == 0
            else L.wrap(
                rng.vonmises(
                    0.0 if j == 1 else math.pi,
                    8.0 if j == 1 else (k1 if j == 2 else k2)[mask],
                    size,
                )
            )
        )
    return phi


def draw_legacy_full(rng, n):
    p, q, y, t, phi = [np.empty(n) for _ in range(5)]
    labels = np.empty(n, dtype="U40")
    col = G.open_unit(rng, n) < 0.2
    selected = rng.choice(5, n, p=[c["weight"] for c in L.CHANNELS])
    for j, c in enumerate(L.CHANNELS):
        use = ~col & (selected == j)
        m = int(use.sum())
        if not m:
            continue
        p[use], q[use], y[use], t[use] = L.ordinary(rng, m, c)
        mode = c["angle"]
        phi[use] = (
            G.LO + G.TAU * G.open_unit(rng, m)
            if mode == "uniform"
            else L.wrap(
                rng.vonmises(
                    math.pi if mode == "away" else 0.0,
                    np.minimum(256.0, 2 * p[use] * q[use]) if mode == "away" else 8.0,
                    m,
                )
            )
        )
        labels[use] = "full_" + c["name"]
    m = int(col.sum())
    if m:
        pp = L.radial(rng, m, G.root_s(), False)
        lim = np.log(G.root_s() / pp)
        yy = -lim + 2 * lim * G.open_unit(rng, m)
        x, a = pp * np.exp(yy) / G.root_s(), pp * np.exp(-yy) / G.root_s()
        lower = np.maximum(x, a)
        z = lower + (1 - lower) * G.open_unit(rng, m)
        centre = (1 - z) * pp
        radius = np.sqrt(G.root_s() ** 2 * x * z * (1 - z) * (1 - a))
        core = np.minimum(G.settings()["sampling"]["collinear_core_radius_GeV"], radius - centre)
        rr = core * G.open_unit(rng, m)
        theta = G.TAU * G.open_unit(rng, m)
        gx = ((1 - z) * pp - rr * np.cos(theta)) / z
        gy = -rr * np.sin(theta) / z
        qq = np.hypot(gx, gy)
        p[col], q[col], y[col], t[col] = pp, qq, yy, np.log(pp * np.exp(yy) * (1 - z) / (z * qq))
        phi[col] = L.wrap(np.arctan2(gy, gx))
        labels[col] = "full_collinear"
    return dict(
        pT1=p,
        pT2=q,
        y1=y,
        y2=t,
        delta_phi_qg=phi,
        overall_phi=G.TAU * G.open_unit(rng, n),
        selected_proposal=labels,
    )


class SamplerD:
    def __init__(self, model):
        self.model = (
            json.loads(Path(model).read_bytes()) if isinstance(model, (str, Path)) else model
        )
        assert self.model["schema"] in ["CGC_HARD_D_JOINT_V1", "CGC_HARD_D_JOINT_PROTECTED_V2"]
        self.mix = np.array(self.model["mixture"], float)
        self.pgrid = np.array(self.model["transverse_grid"], float)
        self.ygrid = np.array(self.model["rapidity_grid"], float)
        self.aw = np.array(self.model["angle_weights"], float)
        self.gap = self.model["gap"]
        self.protection = np.array(self.model.get("adaptive_mixture", [1.0, 0.0, 0.0, 0.0]), float)
        assert np.all(self.protection >= 0) and np.isclose(
            self.protection.sum(), 1, rtol=0, atol=1e-14
        )
        assert np.all(self.mix > 0) and np.isclose(self.mix.sum(), 1, rtol=0, atol=1e-14)
        for grid in [self.pgrid, self.ygrid]:
            assert np.all(grid > 0) and np.isclose(grid.sum(), 1, rtol=0, atol=1e-14)
        assert (
            self.aw.shape == (self.ygrid.shape[0], 4)
            and np.all(self.aw > 0)
            and np.allclose(self.aw.sum(axis=1), 1, rtol=0, atol=1e-14)
        )

    def _aw(self, u):
        return self.aw[
            np.minimum(len(self.aw) - 1, (np.clip(u[..., 2], 0, 1) * len(self.aw)).astype(int))
        ]

    def component_logs(self, v):
        p, q, y, t, phi = G.arrays(v)
        u, base, valid = G.to_unit(v)
        shape = p.shape
        original = dict(zip(G.FIELDS, [p, q, y, t, phi]))
        extreme = valid & (np.minimum(p, q) < 1e-120)
        safe = {
            k: np.where(valid & ~extreme, original[k], 1.0 if k.startswith("pT") else 0.0)
            for k in G.FIELDS
        }
        pp, qq, yy, tt, ff = G.arrays(safe)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            full = L.full_logdensity(safe)
        # Ill-conditioned boundary densities are evaluated for the specified
        # source point in arbitrary precision; no veto or coordinate movement.
        refine = extreme | (
            valid
            & (
                ~np.isfinite(full)
                | (
                    (
                        1
                        - np.exp(
                            np.logaddexp(np.log(pp) + yy, np.log(qq) + tt) - math.log(G.root_s())
                        )
                    )
                    < 1e-9
                )
                | (
                    (
                        1
                        - np.exp(
                            np.logaddexp(np.log(pp) - yy, np.log(qq) - tt) - math.log(G.root_s())
                        )
                    )
                    < 1e-9
                )
            )
        )
        uu = np.where(np.isfinite(u), u, 0.5)
        aa = logsumexp(np.log(self._aw(uu)) + angle_logs(ff, pp, qq), axis=-1)
        adaptive = (
            base
            + np.log(_grid_pdf(uu[..., :2], self.pgrid))
            + np.log(_grid_pdf(uu[..., 2:4], self.ygrid))
            + aa
            + math.log(G.TAU)
        )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            adaptive = logsumexp(
                np.log(self.protection)
                + np.stack([adaptive, *[L.logdensity(arm, safe) for arm in "ABC"]], axis=-1),
                axis=-1,
            )
        d = yy - tt
        Y = (yy + tt) / 2
        dm, yl, span = G.bounds(pp, qq, d)
        g = self.gap
        lp = L.radiallog(pp, G.root_s(), True, g["p_median"], g["p_log_width"])
        lp += L.radiallog(qq, G.root_s() - pp, True, g["q_ratio"] * pp, g["q_log_width"])
        dl = np.stack(
            [
                np.zeros_like(pp) - np.log(2 * dm),
                L.normlog(d, -dm, dm, g["d_mean"], g["d_width"]),
                L.normlog(d, -dm, dm, -g["d_mean"], g["d_width"]),
            ],
            axis=-1,
        )
        lp += logsumexp(np.log(np.array(g["d_weights"])) + dl, axis=-1)
        lp += L.normlog(Y, yl, yl + span, g["Y_mean"], g["Y_width"])
        lp += (
            logsumexp(np.log(PRIOR) + angle_logs(ff, pp, qq), axis=-1)
            - math.log(G.TAU)
            - np.log(pp)
            - np.log(qq)
        )
        result = np.stack([full, adaptive, lp], axis=-1)
        refine |= valid & ((span < 1e-6) | ~np.all(np.isfinite(result), axis=-1))
        if np.any(refine):
            import mpmath as mp
            from .densities import components_mp

            result = result.copy()
            for i in np.flatnonzero(refine):
                point = {k: float(original[k].flat[i]) for k in G.FIELDS}
                with mp.workdps(110):
                    result.reshape(-1, 3)[i] = [
                        float(mp.log(x)) if x > 0 else -np.inf
                        for x in components_mp(point, self.model)
                    ]
        return np.where(valid[..., None], result, -np.inf)

    def logdensity(self, v):
        return logsumexp(np.log(self.mix) + self.component_logs(v), axis=-1)

    def variables(self, rng, n, component=None):
        if component is None:
            select = rng.choice(3, n, p=self.mix)
        else:
            assert component in [0, 1, 2]
            select = np.full(n, component)
        result = {k: np.empty(n) for k in [*G.FIELDS, "overall_phi"]}
        labels = np.empty(n, dtype="U40")
        for j in range(3):
            mask = select == j
            m = int(mask.sum())
            if not m:
                continue
            if j == 0:
                v = draw_legacy_full(rng, m)
                label = v["selected_proposal"]
            elif j == 1:
                inner = rng.choice(4, m, p=self.protection)
                v = {k: np.empty(m) for k in [*G.FIELDS, "overall_phi"]}
                label = np.empty(m, dtype="U40")
                for k in range(4):
                    use = inner == k
                    size = int(use.sum())
                    if not size:
                        continue
                    if k == 0:
                        u = np.column_stack(
                            [
                                _draw_grid(rng, size, self.pgrid),
                                _draw_grid(rng, size, self.ygrid),
                                G.open_unit(rng, size),
                            ]
                        )
                        part = G.from_unit(u, G.TAU * G.open_unit(rng, size))
                        part["delta_phi_qg"] = angle_draw(
                            rng, part["pT1"], part["pT2"], self._aw(u)
                        )
                        label[use] = "joint_adaptive"
                    else:
                        part = L.variables(rng, "ABC"[k - 1], size)
                        label[use] = "protect_" + "ABC"[k - 1]
                    for name in v:
                        v[name][use] = part[name]
            else:
                g = self.gap
                p = L.radial(rng, m, G.root_s(), True, g["p_median"], g["p_log_width"])
                q = L.radial(rng, m, G.root_s() - p, True, g["q_ratio"] * p, g["q_log_width"])
                dm = G.bounds(p, q)
                ch = rng.choice(3, m, p=g["d_weights"])
                d = np.empty(m)
                for k in range(3):
                    use = ch == k
                    size = int(use.sum())
                    d[use] = (
                        (2 * G.open_unit(rng, size) - 1) * dm[use]
                        if k == 0
                        else L.normdraw(
                            rng,
                            size,
                            -dm[use],
                            dm[use],
                            g["d_mean"] if k == 1 else -g["d_mean"],
                            g["d_width"],
                        )
                    )
                _, yl, span = G.bounds(p, q, d)
                Y = L.normdraw(rng, m, yl, yl + span, g["Y_mean"], g["Y_width"])
                v = dict(
                    pT1=p,
                    pT2=q,
                    y1=Y + d / 2,
                    y2=Y - d / 2,
                    delta_phi_qg=angle_draw(rng, p, q, PRIOR),
                    overall_phi=G.TAU * G.open_unit(rng, m),
                )
                label = "large_gap"
            for k in result:
                result[k][mask] = v[k]
            labels[mask] = label
        result["selected_proposal"] = labels
        if not np.all(G.support(result)):
            bad = np.flatnonzero(~G.support(result))
            raise ArithmeticError("Generated support refusal, no redraw: " + str(bad[:10].tolist()))
        return result
