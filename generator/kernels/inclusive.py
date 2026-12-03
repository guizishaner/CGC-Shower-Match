"""Inclusive radial integrals and their quadrature rules."""

import math
import numpy as np
from functools import lru_cache
from numba import njit
from scipy.special import roots_legendre

@lru_cache(maxsize=None)
def rule(order):
    x, w = roots_legendre(order)
    return (1 + x) / 2, w / 2


def panels(edges, order):
    edges = np.unique(edges)
    x, w = rule(order)
    lower = edges[:-1, None]
    span = np.diff(edges)[:, None]
    return (lower + span * x).ravel(), (span * w).ravel()


def fundamental(p2, beta=1.0):
    return beta / (math.pi * (p2 + beta) ** 2)


def adjoint(p2, beta=1.0):
    """Fourier transform of S_F(r)^2 in the adopted color closure."""
    s = np.asarray(p2) / beta
    safe = np.maximum(s, 0.04)
    a = 1 + safe / 4
    i1 = 4 * np.arcsinh(np.sqrt(safe) / 2) / np.sqrt(safe * (safe + 4))
    i2 = (1 + i1) / (2 * a)
    i3 = (1 + 3 * i2) / (4 * a)
    small = np.minimum(s, 0.04)
    value = np.where(
        s < 0.04,
        1 / 6
        + small
        * (
            -1 / 10
            + small
            * (
                3 / 70
                + small * (-1 / 63 + small * (5 / 924 + small * (-1 / 572 + small * 7 / 12870)))
            )
        ),
        (i2 - i3) / safe,
    )
    return 2 * value / (math.pi * beta)


def log_fourier(p2, beta, mu2):
    rho = p2 / beta
    return fundamental(p2, beta) * (math.log(beta / mu2) + 2 * np.log1p(rho) + rho - 1)


def adjoint_log_fourier(p2, beta, mu2, order):
    rho = p2 / beta
    layers = [0, 0.5, 1]
    for distance in np.geomspace(1e-12, 0.4, 27):
        layers.extend((distance, 1 - distance))
    for factor in (0.01, 0.1, 1, 10):
        z = factor / (1 + rho)
        if z < 0.5:
            layers.extend((z, 1 - z))
    x, w = panels(layers, order)
    y = 1 - x
    mass = 1 + rho * x * y
    value = x / mass**2 + 2 * x * y / mass**3 * (
        math.log(beta / mu2) - 3 + 2 * np.log(mass) - 2 * np.log(y)
    )
    return np.dot(w, value) / (math.pi * beta)


def kinematic(p, beta, order):
    """The full KC bracket without its common alpha_s C_F q1 / pi^2."""
    p2, width = p * p, math.sqrt(beta)
    span = [0, p, width]
    span += [p + width * k for k in (-12, -4, -1, -0.2, 0.2, 1, 4, 12) if p + width * k > 0]
    for z in (0.001, 0.01, 0.1, 0.5, 2, 5):
        span.append(z * min(p, width))
    top = max(span)
    k, w = panels(span, order)
    v, wv = panels([0, 0.01, 0.1, 0.5, 1], order)
    k = np.r_[k, top / v]
    w = np.r_[w, wv * top / v**2]
    k2 = k * k
    a = p2 + k2 + beta
    b = 2 * p * k
    d2 = ((p - k) ** 2 + beta) * ((p + k) ** 2 + beta)
    angle0 = beta / math.pi * a / d2**1.5
    angle1 = beta / math.pi * b / d2**1.5
    f = fundamental(p2, beta)
    delta = (2 * (beta - p2) * k2 + k2**2) / (p2 + beta) ** 2
    near = k < min(0.2 * p, width)
    subtracted = angle0 - np.where(k < p, f, 0.0)
    subtracted[near] = f * np.expm1(np.log1p(k2[near] / (p2 + beta)) - 1.5 * np.log1p(delta[near]))
    logarithm = 2 * np.log(p / k)
    bracket = 2 * math.pi / k2 * logarithm * subtracted
    bracket += math.pi**2 * f * angle0 * logarithm**2
    bracket -= 2 * math.pi * p / (p2 + beta) / k * angle1 * logarithm
    return np.dot(w, 2 * k * bracket)


def mixed(p, u, beta, order):
    """I_g with its azimuth integrated analytically on both sides of q=p/u."""
    return mixed_values(p, np.array([u]), beta, order)[0]


def mixed_values(p, fractions, beta, order):

    return mixed_batch(p, fractions, beta, *rule(order))


def longitudinal(x, x_knots, order):
    edges = sorted({x, 1.0, *(x / k for k in x_knots if x < k < 1)})
    return panels(edges, order)


@lru_cache(maxsize=5)
def inclusive_grid(p, x, beta, x_knots, order):
    """Share the five adaptive radial rules across flavours at a single physical node."""
    u, w = longitudinal(x, x_knots, order)
    return u, w, mixed_values(p, u, beta, order)


def inclusive(p, x, beta, mu2, alpha, q1, u, w, qu, order, conv=None):
    """N_q and N_g before shower, for one signed native PDF flavor."""
    p2 = p * p
    f0 = fundamental(p2, beta)
    fa = float(adjoint(p2, beta))
    lf = log_fourier(p2, beta, mu2)
    la = adjoint_log_fourier(p2, beta, mu2, order)
    jp = p / (p2 + beta)
    born = q1 * f0
    pu = p / u
    fu = fundamental(pu * pu, beta) / u**2
    lfu = log_fourier(pu * pu, beta, mu2) / u**2
    interference = jp * pu / ((pu * pu + beta) * math.pi * u)
    real = (1 + u**2) * qu * (lf + lfu - 2 * interference)
    end = 4 * q1 * (lf - jp * jp / math.pi)
    straight = np.dot(w, (real - end) / (1 - u)) + end * math.log1p(-x)
    v, wv = panels([0.0, 0.01, 0.05, 0.2, 0.5, 0.9, 1.0], max(16, order))
    potential_difference = np.log1p(-(1 - v) * (1 + v) * p2 / (beta + p2))
    virtual = (
        -2
        * born
        * np.dot(
            wv, (1 + v**2) * potential_difference / (1 - v) - (1 + v) * math.log((beta + p2) / mu2)
        )
    )
    cdr_q = np.dot(w, (1 - u) * qu * (f0 + fu)) - born
    if conv is None:
        conv = mixed_values(p, u, beta, order)
    ng_real = np.dot(w, qu * (1 + (1 - u) ** 2) / u * (la + lfu - 2 * conv / math.pi))
    ng_cdr = np.dot(w, qu * u * (fa + fu))
    factor = alpha * (4 / 3) / (2 * math.pi)
    kc = 2 * factor / math.pi * q1 * kinematic(p, beta, 2 * order)
    return dict(
        Born=born,
        Nq=born + factor * (straight + virtual + cdr_q) + kc,
        Ng=factor * (ng_real + ng_cdr),
        KC=kc,
        q_real=factor * straight,
        q_virtual=factor * virtual,
        q_cdr=factor * cdr_q,
        g_real=factor * ng_real,
        g_cdr=factor * ng_cdr,
    )


# A worker reuses its compiled kernels in memory. The shared Slurm filesystem
# can lose temporary Numba cache files during a parallel first compilation.
@njit(cache=False)
def radial_integrand(q, p, upper, beta):
    discriminant = math.sqrt(((p - q) ** 2 + beta) * ((p + q) ** 2 + beta))
    denominator = p * p + q * q + beta + discriminant
    t0 = 2 * p * q / denominator
    one_minus_t0 = ((p - q) ** 2 + beta + discriminant) / denominator
    larger = max(q, upper)
    one_minus_t1 = abs(q - upper) / larger
    angle = (q - p) * np.sign(q - upper) * (1 + t0 * (1 - one_minus_t1))
    angle += (p + upper) * q * one_minus_t0 / larger
    angle /= discriminant * (q + upper) * (one_minus_t0 + t0 * one_minus_t1)
    return 2 * q * beta * angle / (q * q + beta) ** 2


@njit(cache=False)
def mixed_batch(p, fractions, beta, nodes, weights):
    """Evaluate I_g using split Gauss panels and the q = q_max / v infinite tail."""
    width = math.sqrt(beta)
    offsets = np.array([-12., -4., -1., -0.25, 0., 0.25, 1., 4., 12.]) * width
    base = np.array([0., 0.1, 0.5, 1., 2., 4., 10.]) * width
    result = np.empty(len(fractions))
    for i, fraction in enumerate(fractions):
        upper = p / fraction
        edges = np.sort(np.concatenate((base, p + offsets, upper + offsets,
                                         np.array([upper / 2, 2 * upper]))))
        total = 0.0
        lower = 0.0
        for edge in edges:
            if edge <= lower:
                continue
            span = edge - lower
            for j, node in enumerate(nodes):
                q = lower + span * node
                total += weights[j] * span * radial_integrand(q, p, upper, beta)
            lower = edge
        for j, node in enumerate(nodes):
            q = lower / node
            total += weights[j] * lower / node**2 * radial_integrand(q, p, upper, beta)
        result[i] = total / fraction
    return result
