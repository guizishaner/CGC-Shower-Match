"""Finite MGBW hard coefficients for the configured projectile PDF."""

import json
import mpmath as mp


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

    from generator.inputs.dipole import hard_dipole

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

    from ..k1_kernel import MGBWPhysicalXHard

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
