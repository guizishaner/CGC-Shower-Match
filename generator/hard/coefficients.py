"""Inclusive, real-emission and subtraction coefficients."""

import json
import math
import mpmath as mp
import numpy as np
from fractions import Fraction
from functools import lru_cache
from scipy.interpolate import RectBivariateSpline

from generator.events.phase_space import transverse_pair
from generator.events.proposals import (
    born_shape,
    limits as born_limits,
    mixture_density,
    normal_mixture,
)
from generator.hard.common_fraction import CommonXHard, Estimate
from generator.hard.models import NativePDF, width_parameters
from generator.hard.physical_fraction import BornPoint, PHYSICAL_SCHEME_ID, PhysicalXHard, RealPoint
from generator.kernels.four_point import (
    blocks,
    companion,
    finite_inelastic as k1_four_point_finite_inelastic,
    four_point_rules,
)
from generator.kernels.inclusive import (
    adjoint as k1_inclusive_adjoint,
    adjoint_log_fourier,
    fundamental,
    inclusive,
    inclusive_grid,
    kinematic,
    mixed,
    panels,
    rule,
)
from generator.tables import H_FIELDS, H_INELASTIC_FIELD, pair_multipliers

def inelastic_error(coarse, fine):
    refinement = abs(fine["finite_inelastic"] - coarse["finite_inelastic"])
    return 2 * refinement + 2 * fine["last_modes_abs"] + fine["endpoint_tail"]


def fundamental_fourier(p2, beta):
    return beta / (mp.pi * (p2 + beta) ** 2)


def mgbw_four_point(p1, p2, beta, mu0, *, include_elastic=True):
    """Return the locally subtracted four-point value with optional elastic add-back."""
    p, q = (np.asarray(v, dtype=float) for v in (p1, p2))
    coarse, fine = (
        k1_four_point_finite_inelastic(p, q, float(beta), float(mu0), table, order)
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


def build_confirmed_hard(config, *, pdf, alpha):
    """Build the reviewed hard provider, excluding area and MC subtraction.

    ``pdf`` returns signed number density f_q. Scales retain the live hard
    rules mu_B=max(pT,mu_min), mu_H=max(sqrt(Mqg^2+KT^2),mu_min). Hard boundaries
    use the configured Lambda and independent DPS reference mu0.
    Poles and rapidity subtraction use LC analytically; only the finite
    coefficients evaluated here carry the restored exact quark Casimir.
    """
    if "development_hard_target" in config:
        raise ValueError("Generating from this archived hard override requires its original driver")
    if config["hard"].get("colour_factors") != "SU3_standard":
        raise ValueError("Explicit standard SU(3) hard Casimirs required")
    if config["hard"].get("colour_prescription") != "LC_subtraction_then_exact_CF":
        raise ValueError("Explicit LC subtraction then finite exact-CF prescription required")

    from generator.hard.models import hard_dipole

    dipole = hard_dipole(config["target"])
    mu_min = mp.mpf(config["hard"]["mu_min_GeV"])
    target_binding = json.dumps(config["target"]["gbw"], sort_keys=True, separators=(",", ":"))
    model = config["target"]["model"]
    target_id = model + ":" + target_binding

    def pt(p):
        return mp.sqrt(mp.fsum(mp.mpf(t) ** 2 for t in p))

    def real_mu2(r):
        x1, x2 = mp.mpf(r.x1), mp.mpf(r.x2)
        p1sq = mp.fsum(mp.mpf(v) ** 2 for v in r.p1)
        p2sq = mp.fsum(mp.mpf(v) ** 2 for v in r.p2)
        # xp*xA*s = Mqg^2 + KT^2 for the original massless hard state.
        return max((x1 + x2) * (p1sq / x1 + p2sq / x2), mu_min**2)


    provider = MGBWPhysicalXHard(
        sqrt_s=config["collision"]["sqrt_s_GeV"],
        x_start=dipole.x_start,
        beta=dipole.beta,
        pdf=pdf,
        alpha=alpha,
        born_mu2=lambda b: max(pt(b.p), mu_min) ** 2,
        real_mu2=real_mu2,
        target_id=target_id,
        scale_id="paired_muB_pT_muH_mTqg_floor_" + mp.nstr(mu_min, 30),
        hard_boundary=config["hard"]["Lambda_GeV"],
        mu0=config["hard"]["mu0_GeV"],
        nc=3,
        digits=config["numerics"]["working_digits"],
    )
    provider.event_relative = mp.mpf(str(config["numerics"]["event_relative"]))
    return provider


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


def gluon_phase(draw, config):
    """Sample the observed gluon across the inclusive and lower H strips."""
    sampling = config["sampling"]
    old = sampling.get("hard_pt_GeV")
    extended = sampling.get("h_pt_GeV", old)
    n = draw["N"]
    index = draw["index"]
    low_n = (n + 7) // 8 if extended != old else 0
    if not low_n or index % 8:
        point = draw["point"]
        return BornPoint(point["x"], point["p"]), mp.mpf(draw["proposal_density"]) * (n - low_n), False
    lo, hi = extended[0], old[0]
    rng = np.random.default_rng(np.random.SeedSequence([6431001, draw["pdg"] + 5, index]))
    p = lo * math.exp(math.log(hi / lo) * rng.random())
    yl, yh = born_limits(np.asarray([p]))
    shape = born_shape()
    mean, width, frac = (shape[k] for k in ("rapidity_mean", "rapidity_width", "rapidity_uniform_fraction"))
    y = float(normal_mixture(rng, 1, yl, yh, mean, width, frac)[0][0])
    phi = math.tau * rng.random()
    density = mixture_density(mp.mpf(y), mp.mpf(float(yl[0])), mp.mpf(float(yh[0])), mean, width, frac)
    density /= math.tau * p * p * math.log(hi / lo)
    x = p * math.exp(y) / config["collision"]["sqrt_s_GeV"]
    return BornPoint(x, (p * math.cos(phi), p * math.sin(phi))), low_n * density, True


def elastic_average(p, q, z, beta, cutoff):
    """Analytic azimuthal mean of the elastic, interference and local FSR terms."""
    omz = 1-z
    a = p*p + q*q + beta
    delta = np.sqrt(((p-q)**2+beta)*((p+q)**2+beta))
    qp = p*p + beta
    split = z*omz
    L = omz*p*p + z*q*q + split*beta
    C2 = (1 - (2*omz*p*p + z*a)/qp)/L
    C1 = (z/qp + split*C2)/L
    C_rel = split*C1
    signed = omz*p - z*q
    lo = abs(signed)
    hi = omz*p + z*q
    r = np.clip((cutoff**2-lo**2)/(hi**2-lo**2),0.,1.)
    sine, cosine = np.sqrt(r), np.sqrt(1-r)
    above = 2*np.arctan2(lo*cosine, hi*sine)/np.maximum(1e-300, lo*hi)
    colden = (p/z)**2 + beta
    atpole = L/split
    # Analytically cancel the apparent 1/|ell_0| in the locally subtracted integral.
    below = (2*np.sign(signed)*np.arctan2(hi*sine, lo*cosine)/(omz*atpole**2)
             * ((colden+atpole)/(z*colden)**2 - 1/qp))
    above = np.where(lo == 0, 2*cosine/np.maximum(1e-300, hi**2*sine), above)
    return beta/np.pi**2 * ((p*p/(qp*qp)+C2)*np.pi*a/delta**3
                            + C1*np.pi/delta + below + C_rel*above)


class HardGluonProjection:
    """Same hard coefficients and cut as the two-body sample, in the one-body measure."""

    def __init__(self, config, angular_data, pdf):
        self.cfg = config
        self.pdf = pdf
        self.pdg = pdf.pdg
        self.gbw = width_parameters(config["target"]["gbw"])
        self.energy = config["collision"]["sqrt_s_GeV"]
        sampling = config["sampling"]
        limits = (0., self.energy * math.sqrt(self.gbw["x_start"]))
        self.lo, self.hi = sampling.get("h_pt_GeV", sampling.get("hard_pt_GeV", limits))
        self.cutoff = config["hard"]["Lambda_GeV"]
        self.scale_min = config["hard"]["mu_min_GeV"]**2
        self.mu = config["hard"]["mu0_GeV"]
        self.axis = angular_data["axis"]
        self.inelastic = RectBivariateSpline(self.axis, self.axis, angular_data["mean"])
        self.lower_interpolator = RectBivariateSpline(self.axis[::2], self.axis[::2],
                                                      angular_data["mean"][::2,::2])
        self.radius = RectBivariateSpline(self.axis,self.axis,angular_data["mesh_radius"],kx=1,ky=1)

    def components(self, p, q, yq, yg, *, numeric=False):
        """Return dPhi_R hard density averaged over phi, with the live DPS logarithm."""
        xq, xg = p*np.exp(yq)/self.energy, q*np.exp(yg)/self.energy
        xh = (p*np.exp(-yq)+q*np.exp(-yg))/self.energy
        xp = xq+xg
        z = xq/xp
        mu2 = np.maximum(xp*xh*self.energy**2, self.scale_min)
        beta = self.gbw["Q0_sq_GeV2"] * (self.gbw["fit_x0"]/xh)**self.gbw["lambda"]
        aq, ag = p/np.sqrt(beta), np.broadcast_to(q/np.sqrt(beta),np.shape(p))
        if np.any(aq > self.axis[-1]) or np.any(ag > self.axis[-1]):
            raise ValueError("Dimensionless H projection outside its interpolation domain")
        log_shift = 2*np.pi*fundamental(aq*aq)*k1_inclusive_adjoint(ag*ag)*np.log(self.mu/np.sqrt(beta))
        mean = self.inelastic.ev(aq,ag)
        inelastic = (mean-log_shift)/beta**2
        fd = np.fromiter((self.pdf.member.xfxQ2(self.pdg,float(x),float(t))
                          for x,t in zip(xp.flat,mu2.flat)),float,xp.size).reshape(xp.shape)
        alpha = np.fromiter((self.pdf.coupling(float(t)) for t in mu2.flat),float,mu2.size).reshape(mu2.shape)
        pref = (4./3.)/(2*np.pi**2)*z*(1+z*z)*fd*alpha
        angular = elastic_average(p,q,z,beta,self.cutoff)+inelastic
        if not numeric:
            return angular * pref
        radial = self.radius.ev(aq,ag)
        interpolation = abs(mean-self.lower_interpolator.ev(aq,ag))
        return angular*pref, (radial+interpolation)*abs(pref)/beta**2

    def integrate(self, q, xg, order, *, numeric=False):
        qmax = self.hi
        Xg = q*q/(self.energy**2*xg)
        A = self.energy*(1-xg)
        B = self.energy*(self.gbw["x_start"]-Xg)
        if not self.lo <= q <= qmax or A <= 0 or B <= 0:
            return (0.,0.) if numeric else 0.
        max_p = min(qmax, math.sqrt(A*B))
        if max_p <= self.lo:
            return (0.,0.) if numeric else 0.
        yg = math.log(self.energy*xg/q)
        p_edges = np.clip([self.lo,1.,.5*q,q,2*q,5.,10.,max_p],self.lo,max_p)
        if self.lo == 0:
            p, wps = panels(np.r_[0, np.geomspace(1e-7 * max_p, max_p, 13)], order)
            measure_p = wps * p
        else:
            ps,wps = panels(np.log(p_edges),order)
            p = np.exp(ps)
            measure_p = wps * p * p
        yl,yh = np.log(p/B),np.log(A/p)
        zc_lo = np.maximum(1e-300,(p-self.cutoff)/(p+q))
        zc_hi = np.minimum(1-1e-15,(p+self.cutoff)/(p+q))
        lc_lo = np.log(zc_lo/(1-zc_lo)*q/p)
        lc_hi = np.log(zc_hi/(1-zc_hi)*q/p)
        edges = np.column_stack([yl,yh,*[np.full(p.shape,yg+t) for t in (-3.,-1.,0.,1.,3.)],
                                 yg+lc_lo,yg+lc_hi])
        edges = np.sort(np.clip(edges,yl[:,None],yh[:,None]),axis=1)
        yn,yw = rule(order)
        widths = np.diff(edges,axis=1)
        ys = edges[:,:-1,None]+widths[:,:,None]*yn
        measures = math.tau*measure_p[:,None,None]*widths[:,:,None]*yw
        pp = np.broadcast_to(p[:,None,None],ys.shape)
        active = measures > 0
        values = self.components(pp[active],q,ys[active],yg,numeric=numeric)
        if numeric:
            return tuple(float(a @ measures[active]) for a in values)
        return float(values @ measures[active])
