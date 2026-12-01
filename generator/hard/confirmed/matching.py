"""First-order matching of the confirmed finite hard target.

The native first-measure definition is explicit input. The integrated Born
compensator and local H-space subtraction must use that same measure and support.
"""

from fractions import Fraction
import mpmath as mp
from .common_x import Estimate
from .physical_x import PHYSICAL_SCHEME_ID


def matched_s(hard, A: Estimate, *, digits=90):
    if hard.get("scheme") != PHYSICAL_SCHEME_ID:
        raise ValueError("Only the explicitly confirmed hard target may enter this matcher")
    if not isinstance(A, Estimate) or A.value < 0:
        raise ValueError("The accepted joint first rate are mandatory")
    with mp.workdps(digits):
        B = mp.mpf(hard["Born"])
        q, g = hard["Sq"], hard["Sg"]
        if hard["scheme"] == PHYSICAL_SCHEME_ID:
            if "target_X" not in hard or "x_start" not in hard:
                raise ValueError("Physical Born support binding required")
            outside = not 0 < mp.mpf(hard["target_X"]) <= mp.mpf(hard["x_start"])
            if outside and any(v != 0 for v in (B, q.value, g.value)):
                raise ValueError("All physical Born/S coefficients must vanish outside X0")
        return dict(
            Sq=Estimate(q.value + B * A.value, q.error + abs(B) * A.error),
            Sg=g,
            compensator=Estimate(B * A.value, abs(B) * A.error),
            scheme=hard["scheme"],
            target_X=hard.get("target_X"),
            x_start=hard.get("x_start"),
        )


def local_counter(B, kernel_density: Estimate, jacobian, *, digits=90):
    """D_MC for ONE resolved inverse history, dPhi_H=J*dPhi_B*dxi.

    B is the boundary-masked PhysicalXHard.born, Eq. (8.1).
    The input kernel is the accepted FIRST rate without Sudakov. The caller
    sums the supported inverse histories for the configured recoil map.
    """
    with mp.workdps(digits):
        J = mp.mpf(jacobian)
        B = mp.mpf(B)
        if not mp.isfinite(J) or J <= 0 or kernel_density.value < 0:
            raise ValueError(
                "Positive phase-space Jacobian and nonnegative accepted kernel required"
            )
        return Estimate(B * kernel_density.value / J, abs(B) * kernel_density.error / J)


def matched_h(hard: Estimate, counters, *, digits=90):
    """Differential coefficient H_matching=H_hard-sum(D_MC).

    The generator evolves each real configuration once using this net weight
    and the common configured colour, shower and fragmentation response.
    The physical hard X_H mask is NOT applied to the MC counter: retain
    actual-first support outside H_hard unless it is also a native veto.
    """
    with mp.workdps(digits):
        counters = tuple(counters)
        if not counters:
            raise ValueError(
                "Declare at least one counter estimate, including an explicit support zero"
            )
        return Estimate(
            hard.value - mp.fsum(v.value for v in counters),
            hard.error + mp.fsum(v.error for v in counters),
        )


def rational_weight(value, *, digits=90):
    """Losslessly preserve the represented decimal, including tiny nonzero tails."""
    if not mp.isfinite(value):
        raise ValueError("Finite represented weight is required")
    f = Fraction(mp.nstr(value, digits, strip_zeros=False))
    return dict(numerator=str(f.numerator), denominator=str(f.denominator))
