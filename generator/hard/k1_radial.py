"""Integrate the MGBW mixed radial kernel on the CPU at a batch of splitting fractions."""

import math

import numpy as np
from numba import njit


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
