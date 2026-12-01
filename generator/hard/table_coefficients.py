"""Signed hard coefficients at explicit projectile and target fractions, without target area."""

import math

import mpmath as mp

from ..inputs.pdf import NativePDF
from .confirmed import BornPoint, RealPoint, build_confirmed_hard
from .table_geometry import H_FIELDS, H_INELASTIC_FIELD, pair_multipliers


def transverse_pair(p1T, p2T, delta_phi):
    if not all(math.isfinite(p) and p > 0 for p in (p1T, p2T)) or not math.isfinite(delta_phi):
        raise ValueError("The pair requires positive finite pT and a finite azimuthal angle")
    phi = abs(math.remainder(delta_phi, math.tau))
    # Keep K_T exactly zero for equal transverse momenta at the back-to-back endpoint.
    py = 0.0 if phi == math.pi else p2T * math.sin(phi)
    return phi, (p1T, 0), (p2T * math.cos(phi), py)


class HardTableCoefficients:
    def __init__(self, config, pdg, *, pdf=None):
        if config["target"]["model"] != "MGBW":
            raise ValueError("Hard table generation currently supports the MGBW dipole")
        if pdg not in config["sampling"]["flavors"]:
            raise ValueError(f"Unconfigured incoming quark flavour {pdg}")
        self.pdf = NativePDF(config, pdg) if pdf is None else pdf
        if self.pdf.pdg != pdg:
            raise ValueError("Native PDF flavour differs from the requested hard flavour")
        with mp.workdps(config["numerics"]["working_digits"]):
            self.provider = build_confirmed_hard(config, pdf=self.pdf.quark, alpha=self.pdf.alpha)

    def single(self, pBT, x, XB):
        """B, Nq and Ng at the observed parton momentum and the supplied X_B."""
        if not math.isfinite(pBT) or pBT <= 0:
            raise ValueError("The single-parton transverse momentum must be positive and finite")
        with mp.workdps(self.provider.digits):
            born = BornPoint(mp.mpf(str(x)), (pBT, 0))
            kernel = self.provider.common(mp.mpf(str(XB)), self.provider.born_mu2(born))
            values, _ = kernel.inclusive_estimate(born.x, born.p, self.provider.event_relative)
        return dict(
            Born=float(values["Born"]),
            Nq=float(values["Nq"].value),
            Nq_error=float(values["Nq"].error),
            Ng=float(values["Ng"].value),
            Ng_error=float(values["Ng"].error),
        )

    def pair(self, p1T, p2T, z, delta_phi, XH, xp):
        """Direct evaluation at all six physical coordinates, with z the quark fraction."""
        four = self.geometry(p1T, p2T, delta_phi, XH)
        return self.assemble_pair(p1T, p2T, z, delta_phi, XH, xp, four=four)

    def dps_shift(self, p1T, p2T, z, delta_phi, XH, xp, *, mu0_table, mu0_run):
        """Change the formal DPS finite part by moving only its local logarithm."""
        with mp.workdps(self.provider.digits):
            p1, p2, x, z = (mp.mpf(str(v)) for v in (p1T, p2T, xp, z))
            state = RealPoint(z * x, (1 - z) * x, (p1, 0),
                              (p2 * mp.cos(delta_phi), p2 * mp.sin(delta_phi)))
            mu2 = self.provider.real_mu2(state)
            kernel = self.provider.common(mp.mpf(str(XH)), mu2)
            prefactor = kernel.alpha(mu2) * x * kernel.pdf(x, mu2) * kernel.C
            prefactor *= z * (1 + z*z) / (2 * mp.pi**2)
            g0 = kernel.F(p1*p1) * kernel.F(p2*p2, adjoint=True)
            ratio = mp.mpf(str(mu0_run)) / mp.mpf(str(mu0_table))
            return -2 * mp.pi * prefactor * g0 * mp.log(ratio)

    def geometry(self, p1T, p2T, delta_phi, XH, *, finite_inelastic=False):
        """Evaluate the finite four-point geometry for direct use or tabulation."""
        from .k1_kernel import mgbw_four_point

        _, p1, p2 = transverse_pair(p1T, p2T, delta_phi)
        with mp.workdps(self.provider.digits):
            target_x = mp.mpf(str(XH))
            if not 0 < target_x <= self.provider.x_start:
                raise ValueError("XH outside the supported small-x domain")
            four = mgbw_four_point(p1, p2, self.provider.beta(target_x), self.provider.mu0,
                                   include_elastic=not finite_inelastic)
            field = H_INELASTIC_FIELD if finite_inelastic else "W4"
            return {field: float(four.value), "W4_error": float(four.error)}

    def assemble_pair(self, p1T, p2T, z, delta_phi, XH, xp, *, four, residual=0.0):
        """Assemble finite H with exact PDF, coupling, hard scale and local angular subtractions."""
        if not (0 < z < 1 and 0 < xp < 1):
            raise ValueError("The pair requires 0 < z,xp < 1")
        phi, p1, p2 = transverse_pair(p1T, p2T, delta_phi)
        with mp.workdps(self.provider.digits):
            z, xp = mp.mpf(str(z)), mp.mpf(str(xp))
            state = RealPoint(z * xp, (1 - z) * xp, p1, p2)
            kernel = self.provider.common(mp.mpf(str(XH)), self.provider.real_mu2(state))
            beta, mu2 = float(kernel.parameters.beta), float(kernel.parameters.mu2)
            prefactor = float(kernel.alpha(mu2) * xp * kernel.pdf(xp, mu2) * kernel.C)
            z = float(z)
            prefactor *= z * (1.0 + z * z) / (2.0 * math.pi**2)
            k2 = (p1T + p2[0]) ** 2 + p2[1] ** 2
            d0, d1 = k2 + beta, (p1T / z) ** 2 + beta
            quark_denominator = p1T * p1T + beta
            f_k = float(kernel.F(k2))
            pole = prefactor * f_k
            if H_INELASTIC_FIELD in four:
                elastic = f_k * (p1T / quark_denominator) ** 2
                w4 = math.fsum((four[H_INELASTIC_FIELD], elastic))
            else:
                w4 = four["W4"]
            # The difference quotient of F(K) and F(p1/z) stays finite as K -> p1/z.
            factors = dict(
                regular=prefactor * w4,
                pole=pole,
                linear=-2.0 * pole / quark_denominator,
                difference=pole * (d0 + d1) / d1**2,
            )
            interpolation_error = abs(prefactor) * residual
            error = abs(prefactor) * four["W4_error"] + interpolation_error
            defined = not (phi == 0 and z == p1T / (p1T + p2T))
            value = 0.0
            if defined:
                boundary = float(kernel.parameters.hard_boundary)
                weights = pair_multipliers(p1T, p2T, z, abs(phi), boundary)
                value = math.fsum(w * factors[k] for w, k in zip(weights, H_FIELDS))
            passed = defined and error <= self.provider.event_relative * abs(value)
            return dict(H=value, H_error=error, H_interpolation_error=interpolation_error,
                        complete_H_gate=bool(passed), defined=defined, **factors)
