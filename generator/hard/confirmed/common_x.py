"""Hard kernels of CGC_confirmed_derivation_zh.pdf, at one external target X.

No shower stop, native first kernel, large-x target factor, or Sudakov appears
in this module. The domain corrections are mandatory parts of S, not optional
plotting corrections. All coefficients exclude the common target area.

Pole cancellation and rapidity subtraction are performed analytically at
leading colour, C_F=N_c/2. This provider evaluates only the resulting finite
coefficients, with their quark Casimir restored to (N_c^2-1)/(2*N_c).
It does not evaluate bare poles or modify the standard BK evolution kernel.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import wraps
import math
from typing import Callable
import mpmath as mp

SCHEME_ID = "confirmed_common_X_reference_LCsub_exactCF_20261118_v4"


@dataclass(frozen=True)
class Parameters:
    sqrt_s: float
    target_x: float
    beta: float
    hard_boundary: float
    mu2: float
    mu0: float = 0.2
    nc: int = 3
    digits: int = 70

    def __post_init__(self):
        for key in ("sqrt_s", "target_x", "beta", "hard_boundary", "mu2", "mu0"):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Positive finite {key} is required")
        if not self.target_x < 1 or self.nc < 2 or self.digits < 40:
            raise ValueError("External target X<1, Nc>=2 and at least 40 digits are required")


@dataclass(frozen=True)
class Estimate:
    value: mp.mpf
    error: mp.mpf = mp.mpf(0)

    def __post_init__(self):
        if not mp.isfinite(self.value) or not mp.isfinite(self.error) or self.error < 0:
            raise ArithmeticError("Nonfinite coefficient or negative error")


def _vec(p):
    if len(p) != 2 or not all(math.isfinite(float(v)) for v in p):
        raise ValueError("A finite transverse two-vector is required")
    return tuple(mp.mpf(v) for v in p)


def _norm2(p):
    return mp.fsum(v * v for v in p)


def _dot(a, b):
    return mp.fsum(x * y for x, y in zip(a, b))


def _at_precision(fn):
    @wraps(fn)
    def wrapped(self, *args, **kwargs):
        with mp.workdps(self.parameters.digits):
            return fn(self, *args, **kwargs)

    return wrapped


class CommonXHard(ABC):
    """Shared finite hard algebra; concrete providers supply dipole kernels.

    ``pdf(x, mu2)`` returns the signed number PDF, not x*f.
    The abstract transforms have no implicit Gaussian fallback.
    The same Parameters instance must cover an entire projection identity.
    """

    def __init__(
        self,
        parameters: Parameters,
        pdf: Callable,
        alpha: Callable,
    ):
        self.parameters = parameters
        self.pdf = pdf
        self.alpha = alpha

    @property
    @_at_precision
    def C(self):
        """Quark Casimir in finite coefficients, after analytic LC subtraction."""
        nc = mp.mpf(self.parameters.nc)
        return (nc * nc - 1) / (2 * nc)

    @property
    @_at_precision
    def kappa(self):
        return mp.mpf(self.alpha(self.parameters.mu2)) / (2 * mp.pi)

    @abstractmethod
    def F(self, p2, adjoint=False):
        """Dipole Fourier transform, with the common target area removed."""
        raise NotImplementedError

    @_at_precision
    def q(self, x, u=1):
        x, u = mp.mpf(x), mp.mpf(u)
        if not 0 < x < u <= 1:
            return mp.mpf(0)
        return x / u * mp.mpf(self.pdf(x / u, self.parameters.mu2))

    @_at_precision
    def born(self, x, p):
        return self.q(x) * self.F(_norm2(_vec(p)))

    @abstractmethod
    def J(self, p):
        """Vector Fourier kernel associated with the selected dipole."""
        raise NotImplementedError

    @abstractmethod
    def A(self, p2):
        """Finite virtual logarithmic transform for the selected dipole."""
        raise NotImplementedError

    @abstractmethod
    def LF(self, p2, adjoint=False):
        """Logarithm-weighted dipole Fourier transform."""
        raise NotImplementedError

    @abstractmethod
    def radial_four_point(self, p1, p2):
        """Finite radial DPS companion for the selected dipole."""
        raise NotImplementedError

    @abstractmethod
    def four_point(self, p1, p2):
        """Finite four-point coefficient and its integration error."""
        raise NotImplementedError

    @abstractmethod
    def h0(self, x1, x2, p1, p2):
        """Locally subtracted real coefficient on the reference domain."""
        raise NotImplementedError

    @_at_precision
    def h_reference(self, x1, x2, p1, p2):
        """Fixed-X H_ref on D={xp<1,xAkin<1}, NOT the physical H mask.

        The reference contribution remains here even when the corresponding
        pair has xAkin>X0: it is required in C_q,C_g, Eqs. (6.33)-(6.34).
        """
        x1, x2 = mp.mpf(x1), mp.mpf(x2)
        if x1 <= 0 or x2 <= 0 or x1 + x2 >= 1:
            return Estimate(mp.mpf(0))
        xa = (_norm2(_vec(p1)) / x1 + _norm2(_vec(p2)) / x2) / mp.mpf(self.parameters.sqrt_s) ** 2
        return Estimate(mp.mpf(0)) if xa >= 1 else self.h0(x1, x2, p1, p2)

    def h_hard(self, x1, x2, p1, p2):
        """Compatibility name for h_reference; physical H is PhysicalXHard.h_hard."""
        return self.h_reference(x1, x2, p1, p2)

    def h1(self, x, p, ell):
        """Finite soft endpoint of h0, with its same Casimir and fixed-X W4.

        This is not the bare rapidity counterterm used in the LC derivation.
        """
        with mp.workdps(self.parameters.digits):
            p, ell = _vec(p), _vec(ell)
            ell2 = _norm2(ell)
            if not ell2:
                raise ValueError("Use the integrated soft limit, not ell=0")
            fk = self.F(_norm2(tuple(a + b for a, b in zip(p, ell))))
            f0 = self.F(_norm2(p))
            difference = fk - f0 if ell2 < self.parameters.hard_boundary**2 else fk
            w4 = self.four_point(tuple(p), tuple(ell))
            pref = 2 * self.kappa * self.C * self.q(x) / mp.pi
            return Estimate(
                pref * (difference / ell2 + 2 * fk * _dot(ell, self.J(p)) / ell2 + w4.value),
                abs(pref) * w4.error,
            )

    def integrate(self, fn, edges):
        """High precision reference quadrature, including its reported error.

        This is a reference evaluator. A production table needs independent
        coordinate/convergence checks in addition to this local estimate.
        """
        with mp.workdps(self.parameters.digits):
            value, error = mp.quadgl(fn, edges, error=True, maxdegree=7)
            return Estimate(value, error + abs(value) * mp.power(10, -self.parameters.digits + 8))

    @abstractmethod
    def disk_average(self, centre, t):
        """Angular average of the displaced dipole Fourier transform."""
        raise NotImplementedError

    def gluon_disk(self, p2, v):
        """Complete displaced disk, Eq. (4.15)/(9.13); no pole-only replacement."""
        with mp.workdps(self.parameters.digits):
            v, p2 = mp.mpf(v), mp.mpf(p2)
            if not 0 < v < 1:
                raise ValueError("Gluon daughter fraction must lie in (0,1)")
            beta = mp.mpf(self.parameters.beta)
            centre = mp.sqrt(p2) / v
            radius = mp.mpf(self.parameters.hard_boundary) / (v * (1 - v))
            f0 = self.F(centre * centre)

            def average(t):
                return self.disk_average(centre, t)

            # Exact alternate identity, useful when the transformed disk grows.
            if radius > centre + 4 * mp.sqrt(beta):
                tail = self.integrate(lambda t: average(t) / t, [radius * radius, mp.inf])
                return Estimate(
                    (self.LF(centre * centre) + 2 * f0 * mp.log1p(-v) - tail.value) / (v * v),
                    tail.error / (v * v),
                )
            edges = sorted(
                set(
                    [mp.mpf(0), radius * radius]
                    + [
                        a * a
                        for a in [
                            max(mp.mpf(0), centre - 2 * mp.sqrt(beta)),
                            centre,
                            centre + 2 * mp.sqrt(beta),
                        ]
                        if 0 < a < radius
                    ]
                )
            )
            finite = self.integrate(lambda t: (average(t) - f0) / t, edges)
            return Estimate(
                (
                    finite.value
                    + f0 * mp.log(self.parameters.hard_boundary**2 / (v * v * self.parameters.mu2))
                )
                / (v * v),
                finite.error / (v * v),
            )

    def quark_core(self, x, p):
        """Eq. (6.14) without KC and finite-domain complement."""
        with mp.workdps(self.parameters.digits):
            x = mp.mpf(x)
            p2 = _norm2(_vec(p))
            B = self.born(x, p)
            li = mp.log(self.parameters.mu0**2 / self.parameters.mu2)
            lf = mp.log(self.parameters.hard_boundary**2 / self.parameters.mu2)
            endpoint = 2 * B * (li + lf - 2 * self.A(p2))

            def numerator(z):
                qz = self.q(x, z)
                final = (
                    mp.mpf(0)
                    if not qz
                    else qz * self.F(p2 / (z * z)) / (z * z) * (lf - 2 * mp.log(z))
                )
                return (1 + z * z) * (qz * self.F(p2) * li + final - 2 * B * self.A(z * z * p2))

            regular = self.integrate(lambda z: (numerator(z) - endpoint) / (1 - z), [0, x, 1])
            cdr = self.integrate(
                lambda z: (1 - z)
                * (
                    self.q(x, z) * (self.F(p2) + (self.F(p2 / (z * z)) / (z * z) if z > x else 0))
                    - 2 * B
                ),
                [0, x, 1],
            )
            factor = self.kappa * self.C
            return Estimate(
                B + factor * (regular.value + cdr.value), abs(factor) * (regular.error + cdr.error)
            )

    def gluon_core(self, x, p):
        """Eq. (6.15) without the finite-domain complement."""
        with mp.workdps(self.parameters.digits):
            x = mp.mpf(x)
            p2 = _norm2(_vec(p))
            fa = self.F(p2, True)
            li = mp.log(self.parameters.mu0**2 / self.parameters.mu2)
            errors = []

            def integrand(v):
                disk = self.gluon_disk(p2, v)
                pref = self.q(x, v)
                kernel = (1 + (1 - v) ** 2) / v
                errors.append(abs(pref * kernel) * disk.error)
                return pref * (
                    kernel * (fa * li + disk.value) + v * (fa + self.F(p2 / (v * v)) / (v * v))
                )

            result = self.integrate(integrand, [x, 1])
            # Sum of sampled local errors is conservative for positive normalized
            # Gauss weights on an interval of length <1; never omit inner error.
            factor = self.kappa * self.C
            return Estimate(factor * result.value, abs(factor) * (result.error + mp.fsum(errors)))

    def domain_threshold(self, x, p, ell):
        x = mp.mpf(x)
        budget = x * self.parameters.sqrt_s**2 - _norm2(_vec(p))
        if not 0 < x < 1 or budget <= 0:
            raise ValueError("Physical Born support 0<x<1 and xg<1 is required")
        return max(x, budget / (budget + _norm2(_vec(ell))))

    def domain_integrand(self, x, p, coordinates, daughter):
        """Three unit-cube variables for the complete Eq. (6.12)/(6.13).

        The radial rational map has full support; its scale is numerical only.
        The logarithmic quark endpoint is combined before evaluation.
        A quadrature/sampler must integrate this value AND its absolute error.
        """
        with mp.workdps(self.parameters.digits):
            a, b, c = map(mp.mpf, coordinates)
            if not all(0 < v < 1 for v in (a, b, c)) or daughter not in ("q", "g"):
                raise ValueError("Open-cube coordinates and q/g daughter required")
            p = _vec(p)
            pt = mp.sqrt(_norm2(p))
            scale = mp.sqrt(self.parameters.beta) + pt
            radius = scale * a / (1 - a)
            phi = mp.atan2(p[1], p[0]) + mp.pi * b
            ell = (radius * mp.cos(phi), radius * mp.sin(phi))
            jac = 2 * mp.pi * scale**2 * a / (1 - a) ** 3
            lower = self.domain_threshold(x, p, ell)
            u = lower + (1 - lower) * c
            if daughter == "q":
                ep = self.h1(x, p, ell)
                real = self.h0(x, mp.mpf(x) * (1 - u) / u, p, ell)
                value = ep.value * mp.log1p(-lower) + (real.value / u - ep.value) / (1 - c)
                # The same connected W4 is present in both terms. Combine its
                # coefficient before propagating error; treating these two
                # perfectly correlated errors independently is singular.
                coeff = (
                    self.kappa
                    * self.C
                    / mp.pi
                    * (
                        2 * self.q(x) * mp.log1p(-lower)
                        + (self.q(x, u) * (1 + u * u) - 2 * self.q(x)) / (1 - c)
                    )
                )
                error = abs(coeff) * self.four_point(tuple(p), tuple(ell)).error
            else:
                real = self.h0(mp.mpf(x) * (1 - u) / u, x, ell, p)
                factor = (1 - lower) / (u * (1 - u))
                value, error = factor * real.value, abs(factor) * real.error
            return Estimate(jac * value, jac * error)

    @abstractmethod
    def kc_radial_integrand(self, x, p, t):
        """Combined radial kinematic correction, with measure dt."""
        raise NotImplementedError

    def kc(self, x, p):
        with mp.workdps(self.parameters.digits):
            pt = mp.sqrt(_norm2(_vec(p)))
            width = mp.sqrt(self.parameters.beta)
            edges = sorted(
                set(
                    [mp.mpf(0), pt * pt, mp.mpf(self.parameters.beta)]
                    + [r * r for r in (pt - 2 * width, pt + 2 * width) if r > 0]
                )
            ) + [mp.inf]
            return self.integrate(lambda t: self.kc_radial_integrand(x, p, t), edges)

    @abstractmethod
    def ig(self, p2, u):
        """Finite mixed-dipole convolution and its integration error."""
        raise NotImplementedError

    @_at_precision
    def nq_numerator(self, x, p, u):
        """(1+u^2)n_q(u) for the finite common-X plus distribution, not a bare pole."""
        u = mp.mpf(u)
        p = _vec(p)
        p2 = _norm2(p)
        B = self.born(x, p)
        real = mp.mpf(0)
        if u > mp.mpf(x):
            pu = tuple(a / u for a in p)
            real = self.q(x, u) * (
                self.LF(p2)
                + self.LF(p2 / (u * u)) / (u * u)
                - 2 * _dot(self.J(p), self.J(pu)) / (mp.pi * u)
            )
        return (1 + u * u) * (real - 2 * B * self.A(u * u * p2))

    @_at_precision
    def ng_integrand(self, x, p, u):
        """Eq. (6.21) integrand, including the CDR finite gluon term."""
        u = mp.mpf(u)
        p2 = _norm2(_vec(p))
        qu = self.q(x, u)
        if not qu:
            return Estimate(mp.mpf(0))
        conv = self.ig(p2, u)
        kernel = (1 + (1 - u) ** 2) / u
        val = qu * (
            kernel * (self.LF(p2, True) + self.LF(p2 / (u * u)) / (u * u) - 2 * conv.value / mp.pi)
            + u * (self.F(p2, True) + self.F(p2 / (u * u)) / (u * u))
        )
        return Estimate(val, abs(qu * kernel) * 2 * conv.error / mp.pi)

    def inclusive(self, x, p, *, kc: Estimate):
        """The document's N_q,N_g at one common reference, not S itself.

        KC is mandatory. No domain integral or W4 is necessary for these
        inclusive targets. With varying-X H, S=N-MH (finite conversion).
        """
        with mp.workdps(self.parameters.digits):
            x = mp.mpf(x)
            p2 = _norm2(_vec(p))
            if not 0 < x < 1 or not p2 > 0 or not isinstance(kc, Estimate):
                raise ValueError("Physical nonzero-p Born and explicit KC required")
            B = self.born(x, p)
            endpoint = self.nq_numerator(x, p, 1)

            def q_integrand(u):
                if u == 1:
                    h = mp.power(10, -self.parameters.digits // 3)
                    return (self.nq_numerator(x, p, 1 - h) - endpoint) / h
                return (self.nq_numerator(x, p, u) - endpoint) / (1 - u)

            q = self.integrate(q_integrand, [0, x, 1])
            cdr = self.integrate(
                lambda u: (1 - u)
                * (
                    self.q(x, u) * (self.F(p2) + (self.F(p2 / (u * u)) / (u * u) if u > x else 0))
                    - 2 * B
                ),
                [0, x, 1],
            )
            inner_errors = []

            def g_integrand(u):
                val = self.ng_integrand(x, p, u)
                inner_errors.append(val.error)
                return val.value

            g = self.integrate(g_integrand, [x, 1])
            fac = self.kappa * self.C
            return dict(
                Nq=Estimate(
                    B + fac * (q.value + cdr.value) + kc.value,
                    abs(fac) * (q.error + cdr.error) + kc.error,
                ),
                Ng=Estimate(fac * g.value, abs(fac) * (g.error + mp.fsum(inner_errors))),
                Born=B,
                KC=kc,
                parameters=self.parameters,
            )

    def domain_corrections(self, x, p, orders=(8, 16, 32, 64), atol=1e-8, rtol=2e-4, progress=None):
        """Full-domain reference tensor quadrature, with no endpoint deletion.

        At least two levels are required. Each level integrates the complete
        open cube, including all W4 error bounds. A failed convergence gate is
        an exception, not a zero-yield event. Faster tables can implement the
        same domain_integrand contract without changing the physics measure.
        """
        import numpy as np
        from itertools import product

        if len(orders) < 2 or any(n < 4 for n in orders):
            raise ValueError("At least two complete tensor rules are required")
        self.domain_threshold(x, p, (1, 0))
        previous = None
        with mp.workdps(self.parameters.digits):
            for n in orders:
                nodes, weights = np.polynomial.legendre.leggauss(n)
                nodes = [mp.mpf(float((u + 1) / 2)) for u in nodes]
                weights = [mp.mpf(float(w / 2)) for w in weights]
                values = []
                errors = []
                for daughter in ("q", "g"):
                    vv = []
                    ee = []
                    for i, j, k in product(range(n), repeat=3):
                        value = self.domain_integrand(
                            x, p, (nodes[i], nodes[j], nodes[k]), daughter
                        )
                        w = weights[i] * weights[j] * weights[k]
                        vv.append(w * value.value)
                        ee.append(abs(w) * value.error)
                    values.append(mp.fsum(vv))
                    errors.append(mp.fsum(ee))
                if previous is not None:
                    error = [
                        errors[i] + previous[1][i] + abs(values[i] - previous[0][i]) for i in (0, 1)
                    ]
                    passed = all(
                        e <= mp.mpf(atol) + mp.mpf(rtol) * abs(v) for v, e in zip(values, error)
                    )
                    if progress:
                        progress(
                            dict(
                                stage="confirmed_domain",
                                order=n,
                                values=values,
                                error=error,
                                passed=passed,
                            )
                        )
                    if passed:
                        return tuple(Estimate(v, e) for v, e in zip(values, error))
                previous = (values, errors)
        raise ArithmeticError(
            "Finite-domain S corrections did not converge; preserve partial terms"
        )

    def s_reference(self, x, p, *, kc: Estimate, domain_q: Estimate, domain_g: Estimate):
        """Assemble S_ref, including KC and both ORIGINAL D complements.

        No default zero or old hard weight is permitted for a missing term.
        These Estimate objects are inputs from the shared transverse integrator.
        """
        with mp.workdps(self.parameters.digits):
            self.domain_threshold(x, p, (1, 0))
            if not all(isinstance(v, Estimate) for v in (kc, domain_q, domain_g)):
                raise TypeError("KC and both finite-domain estimates are mandatory")
            q, g = self.quark_core(x, p), self.gluon_core(x, p)
            return dict(
                scheme=SCHEME_ID,
                kind="common_X_reference",
                parameters=self.parameters,
                Sq=Estimate(
                    q.value + kc.value + domain_q.value, q.error + kc.error + domain_q.error
                ),
                Sg=Estimate(g.value + domain_g.value, g.error + domain_g.error),
                Born=self.born(x, p),
                components=dict(
                    quark_core=q, gluon_core=g, KC=kc, domain_q=domain_q, domain_g=domain_g
                ),
            )

    def evaluate_reference_s(self, x, p, **domain_options):
        """Compute every Eq. (6.14)/(6.15) S_ref term, before C_q,C_g."""
        kc = self.kc(x, p)
        dq, dg = self.domain_corrections(x, p, **domain_options)
        return self.s_reference(x, p, kc=kc, domain_q=dq, domain_g=dg)

    def s_hard(self, x, p, **parts):
        """Compatibility name for s_reference, not the physical S coefficient."""
        return self.s_reference(x, p, **parts)

    def evaluate_s(self, x, p, **domain_options):
        """Compatibility name for evaluate_reference_s."""
        return self.evaluate_reference_s(x, p, **domain_options)
