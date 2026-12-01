"""Inclusive four-momentum support of the unobserved beam remainder."""

from ..runtime import root_s_decimal
from decimal import Decimal as D, localcontext

P4 = ["E", "px", "py", "pz"]


def vector(r):
    return [D(str(r[k])) for k in P4]


def total(rows):
    return [sum((vector(r)[j] for r in rows), D(0)) for j in range(4)]


def empty_beam_support(real):
    """Certify an impossible pp remainder; an inconclusive bound returns None.

    The remainder must be a sum of future-directed on-shell four-vectors.
    Its energy must therefore be positive and its invariant nonnegative.
    Conservative binary64 rounding intervals keep near-boundary inputs out of
    this certificate. This condition does not alter the hard sampling density.
    """
    rows = [r for r in real if not r["origin"].startswith("remnant_")]
    if not rows:
        raise ValueError("The physical state must contain a hard parton")
    with localcontext() as ctx:
        ctx.prec = 90
        energy = root_s_decimal()
        vectors = [vector(r) for r in rows]
        if not all(v.is_finite() for p in vectors for v in p):
            raise ValueError("Nonfinite physical four-momentum")
        summed = [sum((p[j] for p in vectors), D(0)) for j in range(4)]
        remainder = [energy - summed[0], *(-v for v in summed[1:])]
        epsilon = D(2) ** -52
        operations = D(len(rows) + 4)
        gamma = operations * epsilon / (1 - operations * epsilon)
        radii = [gamma * (energy + sum(abs(p[j]) for p in vectors)) for j in range(4)]
        energy_upper = remainder[0] + radii[0]
        spatial_lower = [max(D(0), abs(v) - d) for v, d in zip(remainder[1:], radii[1:])]
        invariant_upper = energy_upper**2 - sum(v * v for v in spatial_lower)
        certificate = dict(
            condition="A sum of positive-energy on-shell unobserved particles must be future causal",
            remainder=[str(v) for v in remainder],
            component_radii=[str(v) for v in radii],
            energy_upper=str(energy_upper),
            invariant_upper_GeV2=str(invariant_upper),
            reason="nonpositive_energy" if energy_upper <= 0 else "spacelike_remainder",
        )
        if energy_upper <= 0 or invariant_upper < 0:
            return certificate
        return None
