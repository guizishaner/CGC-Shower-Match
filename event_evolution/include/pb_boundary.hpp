#pragma once

// A conservative local proposal for the unchanged, physical PB intensity.
// Failed certificates/window exits are UNKNOWN, never a no-emission fallback.
#include "precision.hpp"

struct BoundaryProposalUnavailable : std::runtime_error {
    using std::runtime_error::runtime_error;
};

template <class N> inline N pbVetoNextS(N previous, N slope, N uniform) {
    using std::log;
    using std::sqrt;
    return sqrt(previous * previous - N(2) * log(uniform) / slope);
}
template <class N> inline std::pair<N, N> pbEllipseUnit(N radial, N angular, N pi) {
    using std::cos;
    using std::sin;
    using std::sqrt;
    N radius = sqrt(radial), angle = N(2) * pi * angular;
    return {radius * cos(angle), radius * sin(angle)};
}
inline MP pbCompleteIntensity(MP alpha, MP splitting, MP logRatio, MP mu, MP z, MP pi) {
    // The frozen native mixture has density phat(z)/z. Its thinning retains
    // Pgg(z)/z, hence dz/z becomes dq/(mu*z) in these coordinates.
    return alpha * splitting * exp(logRatio) / (2 * pi * pi * mu * mu * z);
}

struct MPBoundaryProof {
    MP epsilonRoot = MP("1e-130"), qRadius = 1, phiRadius = MP("0.01"), window, top, low, Amax, eta,
       B, C, epsilon;
    std::size_t outsideNodes = 0;
    MP contraction = 0;
    MPBoundaryProof(const MPGeometry &g, double start, double q0, double cap, std::ostream &log) {
        auto j = g.jet(g.mu, g.q);
        if (!(j.A > 0 && j.B > 0 && j.C > 0))
            throw std::runtime_error("Not an interior upper physical apex");
        B = j.B;
        C = j.C;
        top = g.mu + epsilonRoot;
        window = g.mu * MP("1e-8");
        low = top - window;
        if (!(top < mpExact(start) && low > mpExact(q0) && g.q > mpExact(q0) && g.q < mpExact(cap)))
            throw std::runtime_error(
                "Boundary proposal not contained in the original evolution window");
        // Krawczyk inclusion for (g,g_q)=0. The interval Jacobian and its residual
        // are evaluated independently of the Newton stopping criterion.
        MPI xm(g.mu - epsilonRoot, g.mu + epsilonRoot), xq(g.q - epsilonRoot, g.q + epsilonRoot),
            zero(0);
        auto box = g.interval(xm, xq, zero);
        MP D = j.gmu * j.gqq - j.gq * j.gqmu;
        MP inv[2][2] = {{j.gqq / D, -j.gq / D}, {-j.gqmu / D, j.gmu / D}};
        MPI jac[2][2] = {{box.gmu, box.gq}, {box.gqmu, box.gqq}}, error[2][2];
        MP roots[2] = {g.mu, g.q}, f[2] = {j.g, j.gq};
        for (int i = 0; i < 2; ++i) {
            MP center = roots[i] - inv[i][0] * f[0] - inv[i][1] * f[1];
            MPI k(center);
            MP norm = 0;
            for (int n = 0; n < 2; ++n) {
                error[i][n] =
                    MPI(i == n ? 1 : 0) - MPI(inv[i][0]) * jac[0][n] - MPI(inv[i][1]) * jac[1][n];
                norm += mpAbsUpper(error[i][n]);
                k = k + error[i][n] * MPI(-epsilonRoot, epsilonRoot);
            }
            contraction = mpMax(contraction, norm);
            if (!(k.l > roots[i] - epsilonRoot && k.h < roots[i] + epsilonRoot))
                throw std::runtime_error("Krawczyk root inclusion failed");
        }
        if (!(contraction < MP("0.5")))
            throw std::runtime_error("Root contraction not certified");
        bool local = false;
        for (int shrink = 0; shrink < 8 && !local; ++shrink) {
            if (shrink)
                qRadius /= 2;
            auto r = g.interval(MPI(low, top), MPI(g.q - qRadius, g.q + qRadius),
                                MPI(-phiRadius, phiRadius));
            MP diagonal = mpMin((-r.gqq / MPI(B)).l, (-r.gpp / MPI(C)).l),
               off = mpAbsUpper(r.gqp / MPI(sqrt(B * C)));
            eta = diagonal - off;
            Amax = (-r.gmu).h;
            if (!(eta > MP("0.02") && (-r.gmu).l > 0 && Amax > 0))
                continue;
            auto center = g.interval(MPI(top), MPI(g.q), MPI(0));
            MP maxTop = center.g.h + pow(mpAbsUpper(center.gq), 2) / (2 * eta * B);
            if (!(maxTop < 0))
                continue;
            epsilon =
                (mpMax(0, center.g.h) + mpAbsUpper(center.gq) * qRadius + MP("1e-150")) / Amax +
                epsilonRoot;
            MP cover = Amax * (window + epsilon);
            if (!(cover < eta * B * qRadius * qRadius / 8 &&
                  cover < eta * C * phiRadius * phiRadius / 8))
                continue;
            local = true;
        }
        if (!local)
            throw std::runtime_error("Local Hessian/support enclosure is unresolved");
        // At phi=0 each q interval gets a certified upper physical mu. E(q) is
        // minimized by clamping |K| into the interval; enlarged P,M budgets then
        // bound the decreasing upper t-root at the interval's lower q endpoint.
        auto upper = [&](MP l, MP h) {
            MP nearest = mpMax(l, mpMin(g.K, h)), d = g.K - nearest, E = sqrt(g.A2 + d * d);
            E -= mpPad(E);
            MP P = g.Cp - E, N = g.Cm - E;
            P += mpPad(P);
            N += mpPad(N);
            if (!(P > 0 && N > 0))
                return MP(-1);
            MP product = P * N, root = sqrt(product), th = mpMax(0, g.theta - mpPad(g.theta));
            if (l > root - sqrt(th) + mpPad(root))
                return MP(-1);
            MP S = product + l * l - th, disc = S * S - 4 * product * l * l,
               pad = mpPad(S * S) + mpPad(4 * product * l * l);
            if (S < 0 || disc < -pad)
                return MP(-1);
            MP t = g.a * (S + sqrt(mpMax(0, disc) + pad)) / (2 * N * l);
            t += mpPad(t);
            return h + mpMin(g.a + mpPad(g.a), t) + mpPad(h + t);
        };
        struct Cell {
            MP l, h, u;
            bool operator<(const Cell &b) const {
                return u < b.u;
            }
        };
        std::priority_queue<Cell> pending;
        auto add = [&](MP l, MP h) {
            if (h <= l)
                return;
            MP u = upper(l, h);
            if (u >= low)
                pending.push({l, h, u});
        };
        MP qlo = mpExact(q0) - MP("1e-100"),
           qhi = mpMin(mpExact(cap), mpExact(start)) + MP("1e-100");
        add(qlo, mpMin(qhi, g.q - qRadius));
        add(mpMax(qlo, g.q + qRadius), qhi);
        while (!pending.empty()) {
            auto c = pending.top();
            pending.pop();
            if (++outsideNodes > 200000)
                throw std::runtime_error("Global physical-support certificate budget unresolved");
            MP mid = (c.l + c.h) / 2;
            if (!(mid > c.l && mid < c.h))
                throw std::runtime_error("MP support cell cannot subdivide");
            add(c.l, mid);
            add(mid, c.h);
        }
        log << "root_krawczyk_contraction\t" << mpText(contraction) << "\nroot_radius\t"
            << mpText(epsilonRoot) << "\nq_local_radius\t" << mpText(qRadius)
            << "\nphi_local_radius\t" << mpText(phiRadius) << "\nwindow_GeV\t" << mpText(window)
            << "\nA_upper\t" << mpText(Amax) << "\nscaled_hessian_lower\t" << mpText(eta)
            << "\nupper_mu\t" << mpText(top) << "\nB\t" << mpText(B) << "\nC\t" << mpText(C)
            << "\nproposal_epsilon\t" << mpText(epsilon) << "\nglobal_outside_nodes\t"
            << outsideNodes << '\n';
    }
    MP qWidth(MP s) const {
        return sqrt(2 * Amax * s / (eta * B));
    }
    MP phiWidth(MP s) const {
        return sqrt(2 * Amax * s / (eta * C));
    }
};

struct MPBoundaryResult {
    incoming::Chain chain;
    std::uint64_t calls = 0;
    long proposals = 0, physicalVeto = 0, thinningVeto = 0;
    MP maxWeight = 0, delta = 0;
};

inline MPBoundaryResult mpBoundaryVeto(MPBudget &budget, MPGeometry &g,
                                       const MPBoundaryProof &proof,
                                       const tmdshower::SavedPBPrefix &saved,
                                       const incoming::PBTargetDensity &density, const tmdshower::Config &cfg,
                                       double V, unsigned seed, const std::string &output) {
    const double xx = saved.chain.xEnd, kx = saved.kx, ky = saved.ky;
    const MP pi = acos(MP(-1)), normPi = mpExact(incoming::pi), sMax = proof.window + proof.epsilon;
    MP qWidth = proof.qWidth(sMax), phiWidth = proof.phiWidth(sMax), angle = atan2(g.Ky, g.Kx);
    if (angle < 0)
        angle += 2 * pi;
    // Outward double rectangles only supply the certified
    // target density bound used by the ordinary PB veto.
    auto down = [](MP x) {
        return std::nextafter(x.convert_to<double>(), -std::numeric_limits<double>::infinity());
    };
    auto up = [](MP x) {
        return std::nextafter(x.convert_to<double>(), std::numeric_limits<double>::infinity());
    };
    double mlo = down(proof.low), mhi = up(proof.top), qlo = down(g.q - qWidth),
           qhi = up(g.q + qWidth);
    double zl = down(1 - (g.q + qWidth) / proof.low), zh = up(1 - (g.q - qWidth) / proof.top);
    if (!(zl > xx && zh < cfg.zMax && qlo > cfg.Q0 && qhi < V))
        throw BoundaryProposalUnavailable(
            "Local boundary support touches an unresolved original cutoff");
    double pl = down(angle - phiWidth), ph = up(angle + phiWidth), k = std::sqrt(kx * kx + ky * ky),
           latentAngle = std::atan2(ky, kx);
    const auto recoil = incoming::daughterMomentumRange(k, qlo, qhi, pl - latentAngle, ph - latentAngle);
    const double logRatioUpper = density.ratioBound(xx, k, zl, zh, recoil, mlo, mhi);
    // This proof covers one time window. The ordinary continuation processes
    // all lower scales from the original prefix without consuming a trial here.
    if (logRatioUpper == -std::numeric_limits<double>::infinity())
        throw BoundaryProposalUnavailable("No resolved PB transition in the boundary proposal");
    double Pupper = 6 * (zh / (1 - zh) + (1 - zl) / zl + .25), alphaUpper = density.coupling(mlo * mlo);
    MP hUpper = pbCompleteIntensity(mpExact(alphaUpper), mpExact(Pupper), mpExact(logRatioUpper),
                                    mpExact(mlo), mpExact(zl), normPi);
    hUpper *= 1 + MP("1e-10");
    MP areaSlope = 2 * pi * proof.Amax / (proof.eta * sqrt(proof.B * proof.C)),
       rateSlope = hUpper * areaSlope;
    if (!(log(rateSlope * proof.window * proof.window / 2) > 50))
        throw BoundaryProposalUnavailable(
            "Boundary intensity is not in the intended numerical regime");
    std::ofstream trace(output + "/MP_trials.tsv");
    trace << "trial\tdecision\tdelta_mu\tmu\tqT\tphi\tz\tphysical_g\taccept_weight\trng_calls\n";
    std::ofstream binding(output + "/MP_PROPOSAL.tsv");
    binding << "item\tvalue\nlog_ratio_upper\t" << std::setprecision(17) << logRatioUpper
            << "\nh_upper\t" << mpText(hUpper) << "\nrate_slope\t" << mpText(rateSlope)
            << "\nwindow_integrated_envelope\t"
            << mpText(rateSlope *
                      ((proof.window + proof.epsilon) * (proof.window + proof.epsilon) -
                       proof.epsilon * proof.epsilon) /
                      2)
            << '\n';
    std::mt19937_64 rng(seed);
    rng.discard(saved.rngCalls);
    {
        std::ofstream state(output + "/MP_rng_before.txt");
        state << rng;
    }
    MPBoundaryResult result;
    result.chain = saved.chain;
    MP s = proof.epsilon;
    auto uniform = [&]() {
        ++result.calls;
        return mpExact(incoming::uniform(rng));
    };
    const long limit = cfg.maxTry - saved.chain.trials;
    for (long n = 0; n < limit; ++n) {
        ++result.proposals;
        ++result.chain.trials;
        s = pbVetoNextS(s, rateSlope, uniform());
        MP delta = s - proof.epsilon;
        if (delta >= proof.window)
            throw std::runtime_error("MP_WINDOW_EXIT: remaining no-emission mass retained as an "
                                     "unresolved continuation, never discarded");
        MP radial = uniform(), angular = uniform();
        auto unit = pbEllipseUnit(radial, angular, pi);
        MP mu = proof.top - delta;
        MP q = g.q + proof.qWidth(s) * unit.first, offset = proof.phiWidth(s) * unit.second,
           phi = angle + offset, z = 1 - q / mu;
        MP rp, rm, G = g.physical(mu, q, offset, &rp, &rm);
        std::string decision;
        MP w = 0;
        if (!(G > 0 && rp > 0 && rm > 0 && q >= mpExact(cfg.Q0) && q <= mpExact(V) &&
              z > mpExact(xx) && z < mpExact(cfg.zMax) && z * mu <= g.a)) {
            decision = "MP_PHYSICAL_VETO";
            ++result.physicalVeto;
        } else {
            double md = mu.convert_to<double>(), zd = z.convert_to<double>(),
                   qx = (q * cos(phi)).convert_to<double>(),
                   qy = (q * sin(phi)).convert_to<double>();
            const auto [numerator, denominator] = density.numberLogs(
                xx, kx * kx + ky * ky, xx / zd, std::pow(kx + qx, 2) + std::pow(ky + qy, 2), md);
            double P = 6 * (zd / (1 - zd) + (1 - zd) / zd + zd * (1 - zd)),
                   alpha = density.coupling(md * md);
            if (numerator != -std::numeric_limits<double>::infinity()) {
                MP actual = pbCompleteIntensity(mpExact(alpha), mpExact(P),
                                                mpExact(numerator - denominator), mu, z, normPi);
                w = actual / hUpper;
            }
            result.maxWeight = mpMax(result.maxWeight, w);
            if (!(w >= 0 && w <= 1))
                throw std::runtime_error("MP complete kernel exceeds its certified envelope");
            if (uniform() >= w) {
                decision = "MP_THINNING_VETO";
                ++result.thinningVeto;
            } else {
                decision = "MP_ACCEPT";
                MP t = mu - q, minus = g.a * q / t, plus = q * t / g.a;
                MPRealEmission exact{
                    {(plus + minus) / 2, q * cos(phi), q * sin(phi), (plus - minus) / 2},
                    z,
                    mu,
                    mpExact(xx),
                    mpExact(xx) / z};
                incoming::Emission e;
                e.parent = e.daughter = e.emitted = 21;
                e.side = -1;
                e.mass = 0;
                e.trial = result.chain.trials;
                e.branch = result.chain.emissions.size();
                e.z = zd;
                e.scale = md;
                e.xBefore = xx;
                e.xAfter = exact.xAfter.convert_to<double>();
                e.p = Pythia8::Vec4(exact.p.x.convert_to<double>(), exact.p.y.convert_to<double>(),
                                    exact.p.z.convert_to<double>(), exact.p.e.convert_to<double>());
                result.chain.emissions.push_back(e);
                result.chain.xEnd = e.xAfter;
                budget.emissions.push_back(exact);
                result.delta = delta;
            }
        }
        trace << result.chain.trials << '\t' << decision << '\t' << mpText(delta) << '\t'
              << mpText(mu) << '\t' << mpText(q) << '\t' << mpText(phi) << '\t' << mpText(z) << '\t'
              << mpText(G) << '\t' << mpText(w) << '\t' << result.calls << '\n';
        trace.flush();
        if (decision == "MP_ACCEPT") {
            std::mt19937_64 replay(seed);
            replay.discard(saved.rngCalls + result.calls);
            if (replay != rng)
                throw std::runtime_error(
                    "MP RNG call count does not reproduce the actual native generator state");
            std::ofstream state(output + "/MP_rng_after.txt");
            state << rng;
            std::ofstream count(output + "/MP_RNG.tsv");
            count << "item\tvalue\nprefix_calls\t" << saved.rngCalls << "\nnew_calls\t"
                  << result.calls << "\ntotal_calls\t" << saved.rngCalls + result.calls << '\n';
            return result;
        }
    }
    throw std::runtime_error(
        "MP boundary veto original trial budget exhausted; every trial retained");
}
