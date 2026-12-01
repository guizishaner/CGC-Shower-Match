"""Apply physical target fractions, Born projections and the finite reference conversion.

Reference coefficients stay at the observed X_B. Physical H uses the sum
of the TWO daughter minus fractions. C_q,C_g change both the target and
the support AFTER pole cancellation. Every coefficient excludes area.
"""

from dataclasses import dataclass
from functools import lru_cache
import math
import mpmath as mp
from .common_x import CommonXHard, Estimate, Parameters, SCHEME_ID as COMMON_SCHEME, _vec, _norm2

PHYSICAL_SCHEME_ID = "confirmed_exact_XH_fixed_boundary_LCsub_exactCF_20261118_v4"


@dataclass(frozen=True)
class BornPoint:
    x: float
    p: tuple

    def __post_init__(self):
        if not math.isfinite(float(self.x)) or not 0 < self.x < 1:
            raise ValueError("A Born plus fraction in (0,1) is required")
        object.__setattr__(self, "p", tuple(_vec(self.p)))


@dataclass(frozen=True)
class RealPoint:
    x1: float
    x2: float
    p1: tuple
    p2: tuple

    def __post_init__(self):
        if not all(math.isfinite(float(x)) and x > 0 for x in (self.x1, self.x2)):
            raise ValueError("Positive finite daughter plus fractions required")
        object.__setattr__(self, "p1", tuple(_vec(self.p1)))
        object.__setattr__(self, "p2", tuple(_vec(self.p2)))


class PhysicalXHard:
    """One exact H target and a fixed boundary, with finite S conversion.

    ``beta(X)`` must declare its input domain externally; this class never
    freezes or extrapolates it. The two mu2 callables are mandatory. Scale
    changes are included in the same finite conversion as target changes.
    """

    scheme = PHYSICAL_SCHEME_ID
    common_provider = CommonXHard

    def __init__(
        self,
        *,
        sqrt_s,
        x_start,
        beta,
        pdf,
        alpha,
        born_mu2,
        real_mu2,
        target_id,
        scale_id,
        hard_boundary=0.2,
        mu0=0.2,
        nc=3,
        digits=70,
    ):
        if not math.isfinite(float(sqrt_s)) or sqrt_s <= 0 or not 0 < x_start < 1:
            raise ValueError("Physical sqrt(s) and target starting fraction required")
        if not target_id or not scale_id:
            raise ValueError("Explicit target and scale prescription IDs required")
        if not isinstance(digits, int) or digits < 40:
            raise ValueError("At least 40 working decimal digits required")
        with mp.workdps(digits):
            self.sqrt_s = mp.mpf(str(sqrt_s))
            self.x_start = mp.mpf(str(x_start))
            self.hard_boundary = mp.mpf(str(hard_boundary))
            self.mu0 = mp.mpf(str(mu0))
        self.beta = beta
        self.pdf = pdf
        self.alpha = alpha
        self.born_mu2 = born_mu2
        self.real_mu2 = real_mu2
        self.target_id = target_id
        self.scale_id = scale_id
        self.nc = nc
        self.digits = digits

    def xb(self, b):
        with mp.workdps(self.digits):
            return _norm2(_vec(b.p)) / (mp.mpf(b.x) * mp.mpf(self.sqrt_s) ** 2)

    def xa_kin(self, r):
        with mp.workdps(self.digits):
            return (_norm2(_vec(r.p1)) / r.x1 + _norm2(_vec(r.p2)) / r.x2) / mp.mpf(
                self.sqrt_s
            ) ** 2

    def xh(self, r):
        """Eq. (6.25): exact two-body target fraction, one value per H record."""
        return self.xa_kin(r)

    def born_support(self, b):
        with mp.workdps(self.digits):
            return bool(0 < self.xb(b) <= self.x_start)

    def pair_support(self, r):
        with mp.workdps(self.digits):
            return bool(mp.mpf(r.x1) + r.x2 < 1 and 0 < self.xh(r) <= self.x_start)

    def common(self, X, mu2):
        if not 0 < X <= self.x_start:
            raise ValueError("Target outside supplied small-x domain; no freezing or zero fallback")
        return self.common_provider(
            Parameters(
                self.sqrt_s,
                X,
                self.beta(X),
                self.hard_boundary,
                mu2,
                self.mu0,
                self.nc,
                self.digits,
            ),
            self.pdf,
            self.alpha,
        )

    @lru_cache(maxsize=16)
    def reference(self, b):
        """An internal reference evaluator; physical boundary zeros precede it."""
        return self.common(self.xb(b), self.born_mu2(b))

    def reference_at(self, X, mu2):
        """Algebraic control reference, explicitly separate from physical X_B."""
        return self.common(X, mu2)

    def h_hard(self, r):
        with mp.workdps(self.digits):
            if not self.pair_support(r):
                return Estimate(mp.mpf(0))
            return self.common(self.xh(r), self.real_mu2(r)).h0(r.x1, r.x2, r.p1, r.p2)

    def born(self, b):
        """Eq. (8.1), including the physical Born boundary for MC matching."""
        return self.reference(b).born(b.x, b.p) if self.born_support(b) else mp.mpf(0)

    def _frame(self, b):
        inside = self.born_support(b)
        return dict(
            scheme=self.scheme,
            target_X=self.xb(b),
            x_start=self.x_start,
            support_zero=not inside,
            parameters=self.reference(b).parameters if inside else None,
            target_id=self.target_id,
            scale_id=self.scale_id,
        )

    def _zero_s(self, b):
        return dict(
            **self._frame(b),
            Born=mp.mpf(0),
            Sq=Estimate(mp.mpf(0)),
            Sg=Estimate(mp.mpf(0)),
            components={"fixed_boundary_zero": True},
        )

    def pullback(self, b, u, ell, daughter):
        """M_i measure: d2ell du/[u(1-u)]; gluon u=1-z."""
        with mp.workdps(self.digits):
            u = mp.mpf(u)
            if not b.x < u < 1:
                raise ValueError("Daughter projection requires x<u<1")
            other = mp.mpf(b.x) * (1 - u) / u
            ell = tuple(_vec(ell))
            if daughter == "q":
                return RealPoint(b.x, other, tuple(b.p), ell)
            if daughter == "g":
                return RealPoint(other, b.x, ell, tuple(b.p))
            raise ValueError("Daughter must be q or g")

    def projected_x(self, b, u, ell, daughter):
        """Eq. (6.27), SAME formula for quark u=z and gluon u=1-z."""
        with mp.workdps(self.digits):
            u = mp.mpf(u)
            if not b.x < u < 1 or daughter not in ("q", "g"):
                raise ValueError("Open physical daughter projection required")
            return self.xb(b) + u * _norm2(_vec(ell)) / (mp.mpf(b.x) * self.sqrt_s**2 * (1 - u))

    def projection_bounds(self, b, ell):
        """Original u_D and physical u_0; an upper bound <=x is EMPTY."""
        with mp.workdps(self.digits):
            if not self.born_support(b):
                return dict(
                    lower=mp.mpf(b.x),
                    reference_upper=mp.mpf(0),
                    physical_upper=mp.mpf(0),
                    support_zero=True,
                )
            xs = mp.mpf(b.x) * self.sqrt_s**2
            p2 = _norm2(_vec(b.p))
            l2 = _norm2(_vec(ell))
            ref = xs - p2
            phys = self.x_start * xs - p2
            # At X_B=X0 the physical partner has zero transverse area.
            u0 = phys / (phys + l2) if phys > 0 else mp.mpf(0)
            return dict(
                lower=mp.mpf(b.x),
                reference_upper=ref / (ref + l2),
                physical_upper=u0,
                support_zero=False,
            )

    def conversion_integrand(self, b, u, ell, daughter, *, reference=None):
        """[H_ref(X_B,mu_B)-H_hard(X_H,mu_H)]/[u(1-u)].

        Each H0 is locally subtracted before their difference is taken.
        The default reference is the physical observed X_B. An explicit
        fixed common reference may be supplied for control identities.
        """
        with mp.workdps(self.digits):
            if not self.born_support(b):
                return Estimate(mp.mpf(0))
            r = self.pullback(b, u, ell, daughter)
            ref = reference if reference is not None else self.reference(b)
            if mp.mpf(ref.parameters.sqrt_s) != mp.mpf(self.sqrt_s):
                raise ValueError("Reference collision energy differs")
            h0 = ref.h_reference(r.x1, r.x2, r.p1, r.p2)
            h = self.h_hard(r)
            factor = 1 / (mp.mpf(u) * (1 - mp.mpf(u)))
            return Estimate(factor * (h0.value - h.value), factor * (h0.error + h.error))

    def inclusive_targets(self, b):
        if not self.born_support(b):
            return dict(
                **self._frame(b),
                Born=mp.mpf(0),
                KC=Estimate(mp.mpf(0)),
                Nq=Estimate(mp.mpf(0)),
                Ng=Estimate(mp.mpf(0)),
            )
        ref = self.reference(b)
        result = ref.inclusive(b.x, b.p, kc=ref.kc(b.x, b.p))
        result.update(self._frame(b))
        return result

    def _radius2(self, b, physical):
        with mp.workdps(self.digits):
            if not self.born_support(b):
                return mp.mpf(0)
            x = mp.mpf(b.x)
            p2 = _norm2(_vec(b.p))
            budget = (self.x_start if physical else 1) * x * self.sqrt_s**2 - p2
            return max(mp.mpf(0), budget * (1 - x) / x)

    def _cube_point(self, b, coordinates, physical):
        if len(coordinates) != 3 or not all(0 < c < 1 for c in coordinates):
            raise ValueError("Three open unit-cube coordinates required")
        t, angle, v = map(mp.mpf, coordinates)
        x = mp.mpf(b.x)
        u = x + (1 - x) * v
        xs = x * self.sqrt_s**2
        cut = self.x_start if physical else mp.mpf(1)
        width = cut - self.xb(b)
        radius2 = xs * (1 - u) * width / u
        r = mp.sqrt(radius2 * t)
        phi = 2 * mp.pi * angle
        # Complete d2ell*du/[u(1-u)], not just the transverse Jacobian.
        jac = mp.pi * xs * width * (1 - x) / (u * u)
        return (r * mp.cos(phi), r * mp.sin(phi)), u, jac

    def marginal_unit_integrand(self, b, coordinates, daughter):
        """Full physical M_i H on a finite cube, including d2ell and dy.

        u=x+(1-x)*v, ell^2=xs*(1-u)*(X0-XB)*t/u, phi=2*pi*a.
        The complete measure is pi*xs*(X0-XB)*(1-x)/u^2. This is
        the SAME domain x<u<u0(ell), with no artificial transverse cut.
        """
        with mp.workdps(self.digits):
            if daughter not in ("q", "g"):
                raise ValueError("Daughter must be q or g")
            if not self.born_support(b) or not self._radius2(b, True):
                return Estimate(mp.mpf(0))
            ell, u, jac = self._cube_point(b, coordinates, True)
            r = self.pullback(b, u, ell, daughter)
            h = self.h_hard(r)
            return Estimate(jac * h.value, abs(jac) * h.error)

    def conversion_unit_integrand(self, b, coordinates, daughter):
        """Eq. (6.35): common-interval difference PLUS removed strip.

        Map the common region and removed region separately, so a narrow
        physical region cannot disappear between reference-domain nodes.
        The reference H is not subjected to X_H<X0. Both H0 values include
        their full W4 blocks. The two pieces use one open unit cube each.
        """
        with mp.workdps(self.digits):
            if daughter not in ("q", "g"):
                raise ValueError("Daughter must be q or g")
            if not self.born_support(b):
                return Estimate(mp.mpf(0))
            if len(coordinates) != 3 or not all(0 < c < 1 for c in coordinates):
                raise ValueError("Three open unit-cube coordinates required")
            values = []
            errors = []
            if self._radius2(b, True):
                ell, u, jac = self._cube_point(b, coordinates, True)
                delta = self.conversion_integrand(b, u, ell, daughter)
                factor = jac * u * (1 - u)  # delta already includes the rapidity measure.
                values.append(factor * delta.value)
                errors.append(abs(factor) * delta.error)
            t, angle, v = map(mp.mpf, coordinates)
            x = mp.mpf(b.x)
            u = x + (1 - x) * v
            xs = x * self.sqrt_s**2
            minimum = xs * (1 - u) * (self.x_start - self.xb(b)) / u
            width = xs * (1 - u) * (1 - self.x_start) / u
            ell_radius = mp.sqrt(minimum + width * t)
            phi = 2 * mp.pi * angle
            ell = (ell_radius * mp.cos(phi), ell_radius * mp.sin(phi))
            r = self.pullback(b, u, ell, daughter)
            ref = self.reference(b).h_reference(r.x1, r.x2, r.p1, r.p2)
            jac = mp.pi * xs * (1 - self.x_start) * (1 - x) / (u * u)
            values.append(jac * ref.value)
            errors.append(abs(jac) * ref.error)
            return Estimate(mp.fsum(values), mp.fsum(errors))

    def _integrate_cube(
        self, b, fn, *, orders=(8, 16, 32, 64), atol=1e-8, rtol=2e-4, progress=None
    ):
        """Convergence-gated reference tensor rule, including all inner errors.

        This is a numerical estimate, not a rigorous global error bound.
        Failure raises and retains the progress record; it never becomes a
        support zero. Production statistics use the equivalent full ledger.
        """
        import numpy as np
        from itertools import product

        if (
            len(orders) < 2
            or any(type(n) is not int or n < 4 for n in orders)
            or any(a >= c for a, c in zip(orders, orders[1:]))
        ):
            raise ValueError("At least two increasing complete tensor orders >=4 required")
        if (
            not math.isfinite(float(atol))
            or not math.isfinite(float(rtol))
            or atol <= 0
            or rtol <= 0
        ):
            raise ValueError("Positive finite numerical tolerances required")
        previous = None
        with mp.workdps(self.digits):
            for n in orders:
                nodes, weights = np.polynomial.legendre.leggauss(n)
                nodes = [mp.mpf(float((v + 1) / 2)) for v in nodes]
                weights = [mp.mpf(float(w / 2)) for w in weights]
                values = []
                inner = []
                for daughter in ("q", "g"):
                    vv = []
                    ee = []
                    for i, j, k in product(range(n), repeat=3):
                        val = fn(b, (nodes[i], nodes[j], nodes[k]), daughter)
                        weight = weights[i] * weights[j] * weights[k]
                        vv.append(weight * val.value)
                        ee.append(abs(weight) * val.error)
                    values.append(mp.fsum(vv))
                    inner.append(mp.fsum(ee) + 64 * mp.mpf(math.ulp(1.0)) * mp.fsum(map(abs, vv)))
                if previous is not None:
                    errors = [
                        inner[i] + previous[1][i] + abs(values[i] - previous[0][i]) for i in (0, 1)
                    ]
                    passed = all(
                        e <= mp.mpf(atol) + mp.mpf(rtol) * abs(v) for e, v in zip(errors, values)
                    )
                    if progress:
                        progress(
                            dict(
                                stage=fn.__name__,
                                order=n,
                                values=values,
                                error=errors,
                                passed=passed,
                            )
                        )
                    if passed:
                        return dict(
                            q=Estimate(values[0], errors[0]),
                            g=Estimate(values[1], errors[1]),
                            order=n,
                            integrand=fn.__name__,
                            scheme=self.scheme,
                        )
                previous = values, inner
        raise ArithmeticError(
            f"{fn.__name__} failed complete-domain convergence; preserve diagnostics"
        )

    def physical_marginals(self, b, **options):
        if not self.born_support(b) or not self._radius2(b, True):
            return dict(
                q=Estimate(mp.mpf(0)),
                g=Estimate(mp.mpf(0)),
                scheme=self.scheme,
                exact_zero_measure=True,
            )
        return self._integrate_cube(b, self.marginal_unit_integrand, **options)

    def finite_conversions(self, b, **options):
        if not self.born_support(b):
            return dict(
                q=Estimate(mp.mpf(0)),
                g=Estimate(mp.mpf(0)),
                scheme=self.scheme,
                exact_zero_measure=True,
            )
        return self._integrate_cube(b, self.conversion_unit_integrand, **options)

    def evaluate_s(self, b, *, method="marginal", integration_options=None, reference_options=None):
        """Complete physical S, by N-MH or explicitly by S_ref+C_q,C_g.

        The two estimators are alternatives. In particular Delta S_i^D
        appears once in S_ref and must not be added again after C_i.
        """
        if method not in ("marginal", "conversion"):
            raise ValueError("Select marginal or conversion, not both")
        if not self.born_support(b):
            return self._zero_s(b)
        options = {} if integration_options is None else dict(integration_options)
        if method == "marginal":
            inc = self.inclusive_targets(b)
            marg = self.physical_marginals(b, **options)
            result = self.s_from_marginals(
                b, inclusive=inc, marginal_q=marg["q"], marginal_g=marg["g"]
            )
            result["components"] = dict(inclusive=inc, marginals=marg)
        else:
            ref = self.reference(b).evaluate_reference_s(b.x, b.p, **(reference_options or {}))
            conv = self.finite_conversions(b, **options)
            result = self.s_from_conversion(
                b, common_s=ref, conversion_q=conv["q"], conversion_g=conv["g"]
            )
            result["components"] = dict(reference=ref, finite_conversion=conv)
        result["estimator"] = method
        return result

    def inclusive_ledger(self, b, *, original_draws, proposal_density, group_id, inclusive=None):
        """Baseline N_q,N_g records of the alternative complete estimator.

        Combine with real_ledger, NOT with integrated S records. The only
        O(1) Born coefficient belongs to the baseline quark record.
        """
        if (
            isinstance(original_draws, bool)
            or not isinstance(original_draws, int)
            or original_draws < 1
        ):
            raise ValueError("Positive original draw count required")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("A unique original-draw covariance group ID is required")
        inclusive = self.inclusive_targets(b) if inclusive is None else inclusive
        frame = self._frame(b)
        if inclusive.get("scheme") != self.scheme or inclusive["parameters"] != frame["parameters"]:
            raise ValueError("Inclusive target/reference binding differs")
        with mp.workdps(self.digits):
            g = mp.mpf(proposal_density)
            if not mp.isfinite(g) or g <= 0:
                raise ValueError("Positive normalized original Born proposal required")
            factor = 1 / (original_draws * g)
            records = []
            for species, key in (("q", "Nq"), ("g", "Ng")):
                val = inclusive[key]
                records.append(
                    dict(
                        kind="S_inclusive_baseline",
                        species=species,
                        state=b,
                        weight=Estimate(factor * val.value, factor * val.error),
                        Born_order=factor * inclusive["Born"] if species == "q" else mp.mpf(0),
                    )
                )
            return dict(
                **frame,
                records=records,
                group_id=group_id,
                original_draws=original_draws,
                proposal_density=g,
                sampling_group="one Born draw carrying the two inclusive targets",
            )

    def s_from_marginals(self, b, *, inclusive, marginal_q: Estimate, marginal_g: Estimate):
        """S_i=N_i-M_i H_phys; complete physical marginals are mandatory."""
        if not self.born_support(b):
            return self._zero_s(b)
        ref = self.reference(b)
        if inclusive.get("scheme") != self.scheme or inclusive["parameters"] != ref.parameters:
            raise ValueError("Inclusive reference/scale binding differs")
        if not all(isinstance(v, Estimate) for v in (marginal_q, marginal_g)):
            raise TypeError("Both full physical marginal estimates required")
        with mp.workdps(self.digits):
            nq, ng = inclusive["Nq"], inclusive["Ng"]
            return dict(
                **self._frame(b),
                Born=inclusive["Born"],
                Sq=Estimate(nq.value - marginal_q.value, nq.error + marginal_q.error),
                Sg=Estimate(ng.value - marginal_g.value, ng.error + marginal_g.error),
            )

    def s_from_conversion(self, b, *, common_s, conversion_q: Estimate, conversion_g: Estimate):
        """Equivalent S_common(X_B,mu_B)+C_Xmu; domain terms stay included."""
        if not self.born_support(b):
            return self._zero_s(b)
        ref = self.reference(b)
        if common_s.get("scheme") != COMMON_SCHEME or common_s["parameters"] != ref.parameters:
            raise ValueError("Complete common-X S at the observed reference required")
        if not all(isinstance(v, Estimate) for v in (conversion_q, conversion_g)):
            raise TypeError("Both complete finite conversions required")
        with mp.workdps(self.digits):
            q, g = common_s["Sq"], common_s["Sg"]
            return dict(
                **self._frame(b),
                Born=common_s["Born"],
                Sq=Estimate(q.value + conversion_q.value, q.error + conversion_q.error),
                Sg=Estimate(g.value + conversion_g.value, g.error + conversion_g.error),
            )

    def real_ledger(self, r, *, original_draws, proposal_density, group_id):
        """Alternative estimator of H and its TWO finite S compensators.

        Baseline S banks carry N_q and N_g. Do NOT also add integrated
        S=N-MH. These three records share one sampling/covariance group.
        Pushforward record weights have no extra daughter Jacobian.
        The S compensators have Born-order coefficient zero, so no second
        +B*A_MC or Born-first MC counter may be attached to them.
        Their response uses the corresponding S fake-endpoint colour and recoil
        law, independently of the H colour partner.
        """
        if (
            isinstance(original_draws, bool)
            or not isinstance(original_draws, int)
            or original_draws < 1
        ):
            raise ValueError("Positive original draw count required")
        if not isinstance(group_id, str) or not group_id:
            raise ValueError("A unique original-draw covariance group ID is required")
        with mp.workdps(self.digits):
            g = mp.mpf(proposal_density)
            if not mp.isfinite(g) or g <= 0:
                raise ValueError("Positive normalized original H proposal required")
            h = self.h_hard(r)
            factor = 1 / (original_draws * g)
            weight = Estimate(factor * h.value, factor * h.error)
            records = [dict(kind="H", state=r, weight=weight, Born_order=mp.mpf(0))]
            if self.pair_support(r):
                daughters = [BornPoint(r.x1, tuple(r.p1)), BornPoint(r.x2, tuple(r.p2))]
                for species, b in zip(("q", "g"), daughters):
                    if not self.born_support(b):
                        raise ArithmeticError("Exact X_H support must imply both daughter bounds")
                    records.append(
                        dict(
                            kind="S_finite_compensator",
                            species=species,
                            state=b,
                            weight=Estimate(-weight.value, weight.error),
                            Born_order=mp.mpf(0),
                            inside_inclusive_input=True,
                        )
                    )
            return dict(
                scheme=self.scheme,
                records=records,
                group_id=group_id,
                original_draws=original_draws,
                proposal_density=g,
                target_X=self.xh(r),
                target_id=self.target_id,
                scale_id=self.scale_id,
                x_start=self.x_start,
                support_zero=not self.pair_support(r),
                sampling_group="one H draw and its two finite daughter compensators",
            )
