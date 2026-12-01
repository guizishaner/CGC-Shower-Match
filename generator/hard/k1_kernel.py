"""Modified GBW hard coefficients with the Bessel K1 dipole."""

from functools import lru_cache
import math

import mpmath as mp
import numpy as np

from .confirmed.common_x import CommonXHard, Estimate
from .confirmed.physical_x import PhysicalXHard
from .k1_four_point import blocks, companion, finite_inelastic, four_point_rules
from .k1_inclusive import adjoint_log_fourier, inclusive, inclusive_grid, kinematic, mixed


def inelastic_error(coarse, fine):
    refinement = abs(fine["finite_inelastic"] - coarse["finite_inelastic"])
    return 2 * refinement + 2 * fine["last_modes_abs"] + fine["endpoint_tail"]


def fundamental_fourier(p2, beta):
    return beta / (mp.pi * (p2 + beta) ** 2)


def mgbw_four_point(p1, p2, beta, mu0, *, include_elastic=True):
    """Return the locally subtracted four-point value with optional elastic add-back."""
    p, q = (np.asarray(v, dtype=float) for v in (p1, p2))
    coarse, fine = (
        finite_inelastic(p, q, float(beta), float(mu0), table, order)
        for table, order in zip(four_point_rules(), (20, 32))
    )
    value = mp.mpf(fine["finite_inelastic"])
    if include_elastic:
        pair2 = float((p + q) @ (p + q))
        p_squared = float(p @ p)
        value += fundamental_fourier(pair2, beta) * p_squared / (p_squared + float(beta)) ** 2
    return Estimate(value, mp.mpf(inelastic_error(coarse, fine)))


class MGBWCommonXHard(CommonXHard):
    """One K1 target X and one hard scale for all terms in a projection."""

    def F(self, p2, adjoint=False):
        beta = self.parameters.beta
        if adjoint:
            return mp.hyp2f1(3, 2, mp.mpf("2.5"), -p2 / (4 * beta)) / (3 * mp.pi * beta)
        return fundamental_fourier(p2, beta)

    def J(self, p):
        denominator = sum(component**2 for component in p) + self.parameters.beta
        return tuple(component / denominator for component in p)

    def A(self, p2):
        return mp.log((self.parameters.beta + p2) / self.parameters.mu2)

    def LF(self, p2, adjoint=False):
        beta, mu2 = self.parameters.beta, self.parameters.mu2
        if adjoint:
            return mp.mpf(adjoint_log_fourier(float(p2), float(beta), float(mu2), 40))
        rho = p2 / beta
        return self.F(p2) * (mp.log(beta / mu2) + 2 * mp.log1p(rho) + rho - 1)

    def disk_average(self, centre, t):
        beta = self.parameters.beta
        a = centre**2 + t + beta
        radius = mp.sqrt(t)
        discriminant = ((centre - radius) ** 2 + beta) * ((centre + radius) ** 2 + beta)
        return beta * a / (mp.pi * discriminant ** mp.mpf("1.5"))

    def kc_radial_integrand(self, x, p, t):
        p2 = sum(component**2 for component in p)
        pt, k = mp.sqrt(p2), mp.sqrt(t)
        average = self.disk_average(pt, t)
        first = average * 2 * pt * k / (p2 + t + self.parameters.beta)
        f = self.F(p2)
        log = mp.log(p2 / t)
        bracket = 2 * mp.pi / t * log * (average - (f if t < p2 else 0))
        bracket += mp.pi**2 * f * average * log**2
        bracket -= 2 * mp.pi * pt / (p2 + self.parameters.beta) / k * first * log
        return self.alpha(self.parameters.mu2) * self.C * self.q(x) / mp.pi**2 * bracket

    def kc(self, x, p):
        pt, beta = math.hypot(*p), float(self.parameters.beta)
        prefactor = float(self.alpha(self.parameters.mu2) * self.C * self.q(x)) / math.pi**2
        fine = prefactor * kinematic(pt, beta, 80)
        return Estimate(mp.mpf(fine), mp.mpf(2 * abs(fine - prefactor * kinematic(pt, beta, 48))))

    def ig(self, p2, u):
        args = math.sqrt(p2), float(u), float(self.parameters.beta)
        coarse, fine = mixed(*args, 24), mixed(*args, 40)
        return Estimate(mp.mpf(fine), mp.mpf(2 * abs(fine - coarse)))

    def radial_four_point(self, p1, p2):
        """Finite logarithmic DPS companion in the dimensionless L=1 split."""
        beta = float(self.parameters.beta)
        p, q = (np.asarray(v, dtype=float) / math.sqrt(beta) for v in (p1, p2))
        endpoint, _ = companion(p, q, float(self.parameters.mu0) / math.sqrt(beta), 1.0, 32)
        return mp.mpf(2 * math.pi**2 / beta**2 * endpoint)

    @lru_cache(maxsize=256)
    def four_point(self, p1, p2):
        return mgbw_four_point(p1, p2, self.parameters.beta, self.parameters.mu0)

    def pair_estimate(self, x1, x2, p1, p2):
        xp = float(mp.mpf(x1) + x2)
        z = float(mp.mpf(x1) / (mp.mpf(x1) + x2))
        p, q = (np.asarray(momentum, dtype=float) for momentum in (p1, p2))
        beta = float(self.parameters.beta)
        mu2 = float(self.parameters.mu2)
        hard_cut, mu0 = float(self.parameters.hard_boundary), float(self.parameters.mu0)
        prefactor = float(self.alpha(mu2)) * xp * float(self.pdf(xp, mu2)) * float(self.C)
        prefactor = prefactor * z * (1.0 + z * z)
        prefactor /= 2 * math.pi**2
        coarse, fine = (
            blocks(p, q, z, beta, hard_cut, mu0, table, order)
            for table, order in zip(four_point_rules(), (20, 32))
        )
        value = prefactor * fine["H_over_prefactor"]
        error = abs(prefactor) * inelastic_error(coarse, fine)
        estimate = Estimate(mp.mpf(value), mp.mpf(error))
        attempts = [
            dict(level=0, order=20, **coarse),
            dict(
                level=1,
                order=32,
                **fine,
                H=value,
                H_error=error,
                refined_minus_coarse=prefactor
                * (fine["finite_inelastic"] - coarse["finite_inelastic"]),
                beta_GeV2=beta,
                mu2_GeV2=mu2,
            ),
        ]
        return estimate, attempts

    def h0(self, x1, x2, p1, p2):
        if min(x1, x2) <= 0 or x1 + x2 >= 1:
            return Estimate(mp.mpf(0))
        return self.pair_estimate(x1, x2, p1, p2)[0]

    def inclusive_estimate(self, x, p, relative, *, born_rate=None, progress=None):
        pt, x = math.hypot(*p), float(x)
        beta = float(self.parameters.beta)
        mu2 = float(self.parameters.mu2)
        coupling = float(self.alpha(mu2))
        native = getattr(self.pdf, "__self__", None)
        if hasattr(native, "member") and hasattr(native, "xknots"):

            def xf(v):
                return native.member.xfxQ2(native.pdg, v, mu2)

            knots = tuple(native.xknots)
        else:

            def xf(v):
                return float(v * self.pdf(v, mu2))

            knots = ()
        q1 = xf(x)
        previous = None
        attempts = []
        for order in (12, 24, 40, 64, 96):
            u, weight, conv = inclusive_grid(pt, x, beta, knots, order)
            qu = np.array([xf(x / z) for z in u])
            values = inclusive(pt, x, beta, mu2, coupling, q1, u, weight, qu, order, conv)
            if not all(math.isfinite(n) for n in values.values()):
                raise ArithmeticError("Nonfinite MGBW inclusive coefficient")
            attempt = dict(order=order, values=values)
            attempts.append(attempt)
            if previous is not None:
                errors = {
                    key: 2 * abs(v - previous[key]) + 5e-13 * abs(v) for key, v in values.items()
                }
                estimates = {
                    key: Estimate(mp.mpf(values[key]), mp.mpf(errors[key]))
                    for key in ("Nq", "Ng", "KC")
                }
                born = mp.mpf(values["Born"])
                gates = {
                    key: estimates[key].error <= relative * abs(estimates[key].value)
                    for key in ("Nq", "Ng")
                }
                if born_rate is not None:
                    nq = estimates["Nq"]
                    matched = nq.value + born * born_rate.value
                    error = nq.error + abs(born) * born_rate.error
                    gates["Nq_plus_BA"] = error <= relative * abs(matched)
                attempt.update(errors=errors, gates=gates, beta_GeV2=beta, mu2_GeV2=mu2)
                if progress:
                    progress(attempts)
                if all(gates.values()):
                    return dict(Born=born, **estimates), attempts
            previous = values
        raise ArithmeticError("MGBW inclusive coefficient did not converge at the final order")


class MGBWPhysicalXHard(PhysicalXHard):
    common_provider = MGBWCommonXHard

    def inclusive_targets(self, b):
        if not self.born_support(b):
            return super().inclusive_targets(b)
        values, _ = self.reference(b).inclusive_estimate(b.x, b.p, self.event_relative)
        return dict(**values, **self._frame(b))
