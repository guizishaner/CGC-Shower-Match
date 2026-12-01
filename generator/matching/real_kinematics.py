"""Invert an accepted light-quark Born branching in the hard qg phase-space measure."""

from dataclasses import dataclass
import math

import numpy as np


LD = np.longdouble


@dataclass(frozen=True)
class History:
    born: np.ndarray
    t: float
    z: float
    jacobian: float
    mass2: float
    dipole2: float = 0.0
    beta: float = 0.0
    phi: float = 0.0


def norm(p):
    return np.sqrt(np.dot(p, p))


def vector(row):
    return np.array([row[k] for k in ("E", "px", "py", "pz")], dtype=LD)


def massless(spatial):
    return np.r_[norm(spatial), spatial]


def on_shell(v):
    return massless(np.asarray(v, dtype=LD)[1:])


def lightfront(p):
    large = p[0] + abs(p[3])
    small = np.dot(p[1:3], p[1:3]) / large
    return (large, small) if p[3] >= 0 else (small, large)


def pair_mass2(q, g):
    qplus, qminus = lightfront(q)
    gplus, gminus = lightfront(g)
    ptq, ptg = norm(q[1:3]), norm(g[1:3])
    rapidity_gap = np.log(qplus / qminus / (gplus / gminus)) / 2
    angle = np.arctan2(g[2], g[1]) - np.arctan2(q[2], q[1])
    return 4 * ptq * ptg * (np.sinh(rapidity_gap / 2) ** 2 + np.sin(angle / 2) ** 2)


def inverse_i(q, g):
    """Massless hard-only recoil, dPhi_H=J dPhi_B dt dz dphi."""
    k = q + g
    kt2 = np.dot(k[1:3], k[1:3])
    if kt2 <= 0:
        return None
    w = pair_mass2(q, g)
    z = kt2 / (kt2 + w)
    if not 0 < z < 1:
        return None
    kp, km = np.array(lightfront(q)) + np.array(lightfront(g))
    u = lightfront(g)[1] / km
    pplus = z * kp
    born = np.array([(pplus + km) / 2, *k[1:3], (pplus - km) / 2], dtype=LD)
    transverse = g[1:3] - u * k[1:3]
    phi = float(np.arctan2(transverse[1], transverse[0]))
    return History(born, float(u * w), float(z), float(1 / (2 * z * (1 - z))), float(w), phi=phi)


def fsr_parent(q, g):
    """Project a real pair to an on-shell Born point at fixed P+ and P_T."""
    plus = lightfront(q)[0] + lightfront(g)[0]
    transverse = q[1:3] + g[1:3]
    minus = np.dot(transverse, transverse) / plus
    return np.array([(plus + minus) / 2, *transverse, (plus - minus) / 2], dtype=LD)


def inverse_f(q, g, born, recoiler):
    """Invert the native q + lightlike target dipole in the dy d2p measure."""
    qp, gp = lightfront(q)[0], lightfront(g)[0]
    s = (qp + gp) * (LD(recoiler["E"]) - LD(recoiler["pz"]))
    w = pair_mass2(q, g)
    if not 0 < w < s:
        return None
    zl = qp / (qp + gp)
    beta = (s - w) / (s + w)
    z = (w + (s - w) * zl) / (s + w)
    t = w * z * (1 - z)
    # dPhi_H/dPhi_B = dw dz_lc dphi/2, with dz_native = beta dz_lc at fixed w.
    jacobian = 1 / (2 * beta * z * (1 - z))
    ell = q[1:3] - zl * (q[1:3] + g[1:3])
    phi = np.arctan2(ell[1], ell[0])
    return History(born, float(t), float(z), float(jacobian), float(w), float(s), float(beta), float(phi))


def projected_pair(q, g, sqrt_s):
    return {"x1": str(lightfront(q)[0] / sqrt_s), "x2": str(lightfront(g)[0] / sqrt_s),
            "p1": [str(v) for v in q[1:3]], "p2": [str(v) for v in g[1:3]]}
