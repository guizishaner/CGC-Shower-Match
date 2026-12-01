"""Evaluate configured dipoles and their normalized transverse-momentum transforms.

The momentum-space convention is integral d2r/(2*pi)^2 exp(-i*k.r)*S_F(r,x).
The endpoint x=x_start is needed for the initial-condition term. Physical
hard support uses x<x_start. Large-x continuation of a complete cross section
is a separate prescription, not a multiplier on every dipole correlator.
"""

import math


def width_parameters(parameters):
    """Express the width at fit_x0 in GeV squared, including archived input cards."""
    parameters = dict(parameters)
    if "profile_c" in parameters:
        historical = parameters.pop("profile_c")
        if "Q0_sq_GeV2" in parameters and parameters["Q0_sq_GeV2"] != historical:
            raise ValueError("Conflicting Q0_sq_GeV2 and historical profile_c")
        parameters["Q0_sq_GeV2"] = historical
    return parameters


def starting_x(parameters):
    """Read x_start; preserve an explicit historical evolution_x0 alias."""
    new = parameters.get("x_start")
    old = parameters.get("evolution_x0")
    if new is not None and old is not None and new != old:
        raise ValueError("Conflicting x_start and historical evolution_x0")
    value = new if new is not None else old
    if value is None or not math.isfinite(value) or not 0 < value < 1:
        raise ValueError("A finite x_start in (0,1) is required")
    return value


class MGBW:
    """Bessel K1 dipole with beta(x) = Q0^2 (x0/x)^lambda."""

    def __init__(self, target):
        self.parameters = width_parameters(target["gbw"])
        self.x_start = starting_x(self.parameters)

    def beta(self, x):
        p = self.parameters
        # Existing projected endpoint arithmetic can round the boundary upward.
        # Retain its original allowance; do not freeze or extrapolate the input.
        if not math.isfinite(x) or not 0 < x <= self.x_start * (1 + 1e-13):
            raise ValueError("Dipole x outside the declared small-x input domain")
        return p["Q0_sq_GeV2"] * (p["fit_x0"] / x) ** p["lambda"]

    def S_F(self, r, x):
        from scipy.special import k1

        if not math.isfinite(r) or r < 0:
            raise ValueError("Dipole radius must be finite and nonnegative")
        t = r * math.sqrt(self.beta(x))
        return float(t * k1(t)) if t else 1.0

    def N(self, r, x):
        if not math.isfinite(r) or r < 0:
            raise ValueError("Dipole radius must be finite and nonnegative")
        t = r * math.sqrt(self.beta(x))
        if t == 0:
            return 0.0
        if t < 1e-4:
            # Expansion of 1 - t K1(t) avoids loss of significance at the origin.
            logarithm = math.log(t) - math.log(2) + 0.5772156649015329
            return t * t * ((0.5 - logarithm) / 2 + t * t * (1.25 - logarithm) / 16)
        return 1.0 - self.S_F(r, x)

    def log_S(self, kT, x):
        if not math.isfinite(kT) or kT < 0:
            raise ValueError("Transverse momentum must be finite and nonnegative")
        beta = self.beta(x)
        return -math.log(math.pi * beta) - 2 * math.log1p(kT * kT / beta)

    def S(self, kT, x):
        if not math.isfinite(kT) or kT < 0:
            raise ValueError("Transverse momentum must be finite and nonnegative")
        beta = self.beta(x)
        return beta / (math.pi * (kT * kT + beta) ** 2)


def hard_dipole(target):
    if target["model"] != "MGBW":
        raise ValueError("The production hard provider requires the MGBW dipole")
    return MGBW(target)
