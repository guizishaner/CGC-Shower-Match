"""Arbitrary-precision proposal densities and Cartesian Jacobians.

No NumPy/SciPy density helpers or candidate geometry functions are used here.
The legacy component is also reconstructed from its original normalized laws.
"""

from ..runtime import root_s, settings
import math
import mpmath as mp


def M(x):
    return mp.mpf(float(x)) if hasattr(x, "item") else mp.mpf(x)


def normal_mass(a, b):
    if not a < b:
        return mp.mpf(0)
    root = mp.sqrt(2)
    if a > 0:
        return (mp.erfc(a / root) - mp.erfc(b / root)) / 2
    if b < 0:
        return (mp.erfc(-b / root) - mp.erfc(-a / root)) / 2
    return (mp.erf(b / root) - mp.erf(a / root)) / 2


def tn(x, low, high, mean, sigma):
    if not low < x < high:
        return mp.mpf(0)
    a = (low - mean) / sigma
    b = (high - mean) / sigma
    return mp.exp(-(((x - mean) / sigma) ** 2) / 2) / (
        sigma * mp.sqrt(2 * mp.pi) * normal_mass(a, b)
    )


def radial(p, maximum, focus=False, median=1, width=1):
    if not 0 < p < maximum:
        return mp.mpf(0)
    if not focus:
        return 2 * (maximum + 2) / (maximum * (p + 2) ** 2)
    mu = mp.log(median)
    sigma = M(width)
    b = (mp.log(maximum) - mu) / sigma
    return mp.exp(-(((mp.log(p) - mu) / sigma) ** 2) / 2) / (
        p * sigma * mp.sqrt(2 * mp.pi) * normal_mass(-mp.inf, b)
    )


def vm(phi, mean, kappa):
    return mp.exp(kappa * mp.cos(phi - mean)) / (2 * mp.pi * mp.besseli(0, kappa))


def angles(phi, p, q):
    lo = M(math.pi / 180)
    hi = M(math.pi / 2)
    sigmas = [min(hi, max(lo, a / mp.sqrt(p * q))) for a in [mp.mpf(".5"), mp.mpf(2)]]
    return [
        1 / (2 * mp.pi),
        vm(phi, 0, 8),
        vm(phi, mp.pi, 1 / sigmas[0] ** 2),
        vm(phi, mp.pi, 1 / sigmas[1] ** 2),
    ]


def longitudinal(p, q, d):
    E = mp.mpf(root_s())
    dm = mp.acosh((E * E - p * p - q * q) / (2 * p * q))
    a = p * mp.exp(d / 2) + q * mp.exp(-d / 2)
    b = p * mp.exp(-d / 2) + q * mp.exp(d / 2)
    low = mp.log(b / E)
    high = mp.log(E / a)
    return dm, low, high


def support_mp(v, dps=110):
    with mp.workdps(dps):
        p, q, y, t, phi = [M(v[k]) for k in ["pT1", "pT2", "y1", "y2", "delta_phi_qg"]]
        E = mp.mpf(root_s())
        return bool(
            p > 0
            and q > 0
            and (p * mp.exp(y) + q * mp.exp(t)) < E
            and (p * mp.exp(-y) + q * mp.exp(-t)) < E
            and M(-math.pi / 2) <= phi < M(3 * math.pi / 2)
        )


def base_density_mp(v, dps=110):
    with mp.workdps(dps):
        if not support_mp(v, dps):
            return mp.mpf(0)
        p, q, y, t = [M(v[k]) for k in ["pT1", "pT2", "y1", "y2"]]
        dm, low, high = longitudinal(p, q, y - t)
        return (
            radial(p, root_s())
            * radial(q, root_s() - p)
            / (2 * dm * (high - low) * (2 * mp.pi) ** 2 * p * q)
        )


def legacy_full_mp(v, log=False, dps=110):
    with mp.workdps(dps):
        if not support_mp(v, dps):
            return mp.ninf if log else mp.mpf(0)
        p, q, y, t, phi = [M(v[k]) for k in ["pT1", "pT2", "y1", "y2", "delta_phi_qg"]]
        E = mp.mpf(root_s())
        xp = p * mp.exp(y) / E
        xa = p * mp.exp(-y) / E
        top = E * mp.sqrt((1 - xp) * (1 - xa))
        lo = mp.log(q / (E * (1 - xa)))
        hi = mp.log(E * (1 - xp) / q)
        lim = mp.log(E / p)
        specs = [
            dict(w=0.2, focus=False, angle="uniform"),
            dict(
                w=0.25, focus=True, median=1.5, width=0.9, ratio=0.65, rwidth=1.1, angle="uniform"
            ),
            dict(w=0.25, focus=True, median=2.0, width=0.8, balanced=True, sigma=0.6, angle="away"),
            dict(w=0.15, focus=True, median=2.0, width=0.9, ratio=1.0, rwidth=0.7, angle="near"),
            dict(w=0.15, focus=True, median=7.0, width=0.9, ratio=1.0, rwidth=0.5, angle="away"),
        ]
        total = mp.mpf(0)
        for c in specs:
            focus = c["focus"]
            f = radial(p, E, focus, M(c.get("median", 1)), c.get("width", 1))
            f *= tn(y, -lim, lim, M(4.5), M(2)) if focus else 1 / (2 * lim)
            f *= (
                tn(q, 0, top, p, M(c["sigma"]))
                if c.get("balanced")
                else radial(q, top, focus, M(c.get("ratio", 1)) * p, c.get("rwidth", 1))
            )
            f *= tn(t, lo, hi, M(4.5), M(2)) if focus else 1 / (hi - lo)
            f *= (
                1 / (2 * mp.pi)
                if c["angle"] == "uniform"
                else vm(
                    phi,
                    mp.pi if c["angle"] == "away" else mp.mpf(0),
                    min(256, 2 * p * q) if c["angle"] == "away" else 8,
                )
            )
            total += M(c["w"]) * f / (2 * mp.pi * p * q)
        z = 1 / (1 + q * mp.exp(t - y) / p)
        centre = (1 - z) * p
        radius = mp.sqrt(E * E * xp * z * (1 - z) * (1 - xa))
        core = min(
            mp.mpf(str(settings()["sampling"]["collinear_core_radius_GeV"])), radius - centre
        )
        rho = mp.sqrt(((1 - z) * p - z * q * mp.cos(phi)) ** 2 + (z * q * mp.sin(phi)) ** 2)
        col = mp.mpf(0)
        if max(xp, xa) < z < 1 and 0 < rho < core:
            col = (
                radial(p, E)
                / (2 * lim)
                * (z**3 * (1 - z))
                / ((2 * mp.pi) ** 2 * (1 - max(xp, xa)) * core * p * rho)
            )
        total = mp.mpf(".8") * total + mp.mpf(".2") * col
        return +mp.log(total) if log else +total


def legacy_abc_mp(v, dps=110, full=None):
    with mp.workdps(dps):
        if not support_mp(v, dps):
            return [mp.mpf(0)] * 3
        p, q, y, t, phi = [M(v[k]) for k in ["pT1", "pT2", "y1", "y2", "delta_phi_qg"]]
        E = mp.mpf(root_s())
        xp = p * mp.exp(y) / E
        xa = p * mp.exp(-y) / E
        lim = mp.log(E / p)
        top = E * mp.sqrt((1 - xp) * (1 - xa))
        lo = mp.log(q / (E * (1 - xa)))
        hi = mp.log(E * (1 - xp) / q)
        marginal = mp.mpf(0)
        for median, width, balanced, ratio, rwidth in [
            (2.0, 0.8, True, 1.0, 1.0),
            (7.0, 0.9, False, 1.0, 0.5),
        ]:
            f = radial(p, E, True, M(median), width) * tn(y, -lim, lim, M(4.5), M(2))
            f *= (
                tn(q, 0, top, p, M(0.6)) if balanced else radial(q, top, True, M(ratio) * p, rwidth)
            )
            marginal += f * tn(t, lo, hi, M(4.5), M(2)) / (2 * (2 * mp.pi) * p * q)
        angular = angles(phi, p, q)
        bangle = mp.fsum(w * x for w, x in zip(map(mp.mpf, [".1", ".1", ".4", ".4"]), angular))
        aangle = (
            1 / M(math.radians(30))
            if M(math.radians(165)) <= phi < M(math.radians(195))
            else mp.mpf(0)
        )
        edges = list(map(mp.mpf, [0, 1, 2, 4, 8, 16, root_s()]))
        j = next(j for j in range(6) if edges[j] <= p < edges[j + 1])
        a, b = edges[j], edges[j + 1]
        cp = 1 / (6 * (p + 2) ** 2 * (1 / (a + 2) - 1 / (b + 2)))
        cf = cp * tn(y, -lim, lim, M(4.5), M(2))
        cf *= (tn(q, 0, top, p, M(0.6)) + radial(q, top, True, M(0.7) * p, 1.1)) / 2
        cf *= tn(t, lo, hi, M(4.5), M(2)) * bangle / (2 * mp.pi * p * q)
        full = legacy_full_mp(v, dps=dps) if full is None else full
        return [
            mp.mpf(".2") * full + mp.mpf(".8") * marginal * aangle,
            mp.mpf(".2") * full + mp.mpf(".8") * marginal * bangle,
            mp.mpf(".2") * full + mp.mpf(".8") * cf,
        ]


def components_mp(v, model, dps=110):
    with mp.workdps(dps):
        if not support_mp(v, dps):
            return [mp.mpf(0)] * 3
        p, q, y, t, phi = [M(v[k]) for k in ["pT1", "pT2", "y1", "y2", "delta_phi_qg"]]
        E = mp.mpf(root_s())
        d = y - t
        Y = (y + t) / 2
        dm, lo, hi = longitudinal(p, q, d)
        u = [
            p / E * (E + 2) / (p + 2),
            q / (E - p) * (E - p + 2) / (q + 2),
            (d + dm) / (2 * dm),
            (Y - lo) / (hi - lo),
        ]

        def index(x, n):
            return min(n - 1, max(0, int(mp.floor(x * n))))

        pg = model["transverse_grid"]
        yg = model["rapidity_grid"]
        a = model["angle_weights"]
        ng = len(yg)
        nm = len(yg[0])
        gp = M(pg[index(u[0], len(pg))][index(u[1], len(pg[0]))]) * len(pg) * len(pg[0])
        gy = M(yg[index(u[2], ng)][index(u[3], nm)]) * ng * nm
        angular = angles(phi, p, q)
        aw = a[index(u[2], len(a))]
        ap = mp.fsum(M(w) * x for w, x in zip(aw, angular))
        adaptive = base_density_mp(v, dps) * gp * gy * (2 * mp.pi) * ap
        full = legacy_full_mp(v, dps=dps)
        protection = model.get("adaptive_mixture", [1.0, 0.0, 0.0, 0.0])
        if any(protection[1:]):
            old = legacy_abc_mp(v, dps, full)
            adaptive = M(protection[0]) * adaptive + mp.fsum(
                M(w) * x for w, x in zip(protection[1:], old)
            )
        g = model["gap"]
        gap = radial(p, E, True, M(g["p_median"]), g["p_log_width"]) * radial(
            q, E - p, True, M(g["q_ratio"]) * p, g["q_log_width"]
        )
        dw = list(map(M, g["d_weights"]))
        gap *= (
            dw[0] / (2 * dm)
            + dw[1] * tn(d, -dm, dm, M(g["d_mean"]), M(g["d_width"]))
            + dw[2] * tn(d, -dm, dm, -M(g["d_mean"]), M(g["d_width"]))
        )
        gap *= tn(Y, lo, hi, M(g["Y_mean"]), M(g["Y_width"]))
        gap *= mp.fsum(
            w * x for w, x in zip(map(mp.mpf, [".25", ".15", ".30", ".30"]), angular)
        ) / (2 * mp.pi * p * q)
        return [full, +adaptive, +gap]


def density_mp(v, model, dps=110):
    with mp.workdps(dps):
        return +mp.fsum(M(w) * x for w, x in zip(model["mixture"], components_mp(v, model, dps)))


def cartesian_from_unit(u):
    E = mp.mpf(root_s())
    s = mp.mpf(2)
    p = s * E * u[0] / (s + E * (1 - u[0]))
    top = E - p
    q = s * top * u[1] / (s + top * (1 - u[1]))
    dm = mp.acosh((E * E - p * p - q * q) / (2 * p * q))
    d = (2 * u[2] - 1) * dm
    lo = mp.log((p * mp.exp(-d / 2) + q * mp.exp(d / 2)) / E)
    hi = mp.log(E / (p * mp.exp(d / 2) + q * mp.exp(-d / 2)))
    Y = lo + (hi - lo) * u[3]
    phi = 2 * mp.pi * u[5]
    relative = -mp.pi / 2 + 2 * mp.pi * u[4]
    return [
        Y + d / 2,
        p * mp.cos(phi),
        p * mp.sin(phi),
        Y - d / 2,
        q * mp.cos(phi + relative),
        q * mp.sin(phi + relative),
    ]


def signed_cartesian_jacobian(u, dps=100):
    with mp.workdps(dps):
        u = list(map(M, u))
        matrix = mp.matrix(6, 6)
        for i in range(6):
            for j in range(6):

                def entry(x):
                    point = u.copy()
                    point[j] = x
                    return cartesian_from_unit(point)[i]

                matrix[i, j] = mp.diff(entry, u[j])
        return +mp.det(matrix)
