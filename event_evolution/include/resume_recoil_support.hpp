// Bound recoil support during continuation of a retained PB history.
#include "runtime_parameters.hpp"
// Conservative proposal support for the CURRENT common hard recoil map.
// Each accepted candidate satisfies the complete recoil and beam-budget map.
#pragma once
struct RecoilSupport {
    using L = long double;
    const PhysicalBudget &budget;
    L a = 0, A2 = 0, Kx = 0, Ky = 0, Cp = 0, Cm = 0, threshold = 0, scale = 0;
    double cap = 0;
    static constexpr L eps = 4096.L * std::numeric_limits<double>::epsilon();
    L guard(L v = 0) const {
        return eps * (1 + cgcEnergy() + scale + std::abs(v));
    }
    RecoilSupport(const PhysicalBudget &b, const incoming::Chain &prefix, double x, double limit)
        : budget(b), a(L(x) * cgcEnergy()), cap(limit) {
        L E = 0, Pz = 0;
        for (auto &q : b.legs) {
            L px = q.p.px(), py = q.p.py(), pz = q.p.pz(), m = q.m;
            E += std::sqrt(m * m + px * px + py * py + pz * pz);
            Kx += px;
            Ky += py;
            Pz += pz;
        }
        scale = E;
        A2 = std::max(0.L, E * E - Kx * Kx - Ky * Ky - eps * (1 + E * E + Kx * Kx + Ky * Ky));
        L pp = 0, pm = 0;
        for (int i : b.other) {
            auto p = cgc8::momentum(b.original[i]);
            pp += L(p.e()) + p.pz();
            pm += L(p.e()) - p.pz();
        }
        for (auto &e : prefix.emissions) {
            pp += L(e.p.e()) + e.p.pz();
            pm += L(e.p.e()) - e.p.pz();
            Kx -= e.p.px();
            Ky -= e.p.py();
        }
        Cp = cgcEnergy() - Pz - pp;
        Cm = cgcEnergy() + Pz - pm;
        auto A = b.a, B = b.b;
        L tx = 0, ty = 0;
        for (int i : b.ai) {
            auto p = cgc8::momentum(b.original[i]);
            tx += p.px();
            ty += p.py();
        }
        for (int i : b.bi) {
            auto p = cgc8::momentum(b.original[i]);
            tx += p.px();
            ty += p.py();
        }
        L ma = cgc8::transverseMass(A, b.ax, b.ay),
          mb = cgc8::transverseMass(B, double(tx - b.ax), double(ty - b.ay));
        threshold = std::pow(std::sqrt(ma) + std::sqrt(mb), 2);
        threshold = std::max(0.L, threshold - eps * (1 + threshold + cgcEnergy() * cgcEnergy()));
    }
    std::vector<std::pair<double, double>> intervals(double lo, double) const {
        // E_h(new)>=sqrt(A2), hence these are upper bounds on both remaining
        // light-front budgets. R+ R- >= threshold further bounds each emission.
        L rp = Cp - std::sqrt(A2), rm = Cm - std::sqrt(A2);
        rp += guard(rp);
        rm += guard(rm);
        if (!(rp > 0 && rm > 0))
            return {};
        L U = rp - threshold / rm, V = rm - threshold / rp;
        U += guard(U);
        V += guard(V);
        if (!(U > 0 && V > 0))
            return {};
        L lower = a / (a + V);
        lower -= guard(lower);
        double zl =
            std::max(0., std::nextafter(double(lower), -std::numeric_limits<double>::infinity()));
        L c = a * U / (L(lo) * lo);
        c += guard(c);
        if (c >= .25L)
            return {{zl, 1.}};
        if (c <= 0)
            return {};
        L small = 2 * c / (1 + std::sqrt(1 - 4 * c)), large = 1 - small;
        small += guard(small);
        large -= guard(large);
        double zh =
            std::min(1., std::nextafter(double(small), std::numeric_limits<double>::infinity()));
        double zbig =
            std::max(0., std::nextafter(double(large), -std::numeric_limits<double>::infinity()));
        if (zh >= zbig)
            return {{zl, 1.}}; // merge outward overlap, never double count
        std::vector<std::pair<double, double>> out;
        if (zl < zh)
            out.push_back({zl, zh});
        if (std::max(zl, zbig) < 1)
            out.push_back({std::max(zl, zbig), 1.});
        return out;
    }
    bool possible(double lo, double hi, double zl, double zh, double pl, double ph) const {
        L qlo = std::max(L(parameters().number("Q_stop_I")), (1 - L(zh)) * lo),
          qhi = std::min(L(cap), (1 - L(zl)) * hi);
        qlo = std::max(0.L, qlo - guard(qlo));
        qhi += guard(qhi);
        if (qlo > qhi)
            return false;
        if (L(zl) * lo > a + guard(a))
            return false;
        L k = std::hypot(Kx, Ky);
        double angle = std::atan2(double(Ky), double(Kx));
        L cosine = std::max(std::cos(pl - angle), std::cos(ph - angle));
        double location = angle + 2 * incoming::pi * std::ceil((pl - angle) / (2 * incoming::pi));
        if (location <= ph + double(guard(ph)))
            cosine = 1;
        cosine = std::min(1.L, cosine + eps * (1 + std::abs(pl) + std::abs(ph)));
        L q = std::clamp(k * cosine, qlo, qhi), r2 = k * k + q * q - 2 * k * q * cosine;
        r2 = std::max(0.L, r2 - eps * (1 + k * k + q * q));
        L emin = std::sqrt(A2 + r2);
        emin = std::max(0.L, emin - guard(emin));
        L minus = a * (1 - L(zh)) / zh,
          plus = L(lo) * lo * std::min(L(zl) * (1 - L(zl)), L(zh) * (1 - L(zh))) / a;
        minus = std::max(0.L, minus - guard(minus));
        plus = std::max(0.L, plus - guard(plus));
        L rp = Cp - emin - plus, rm = Cm - emin - minus;
        rp += guard(rp);
        rm += guard(rm);
        if (!(rp > 0 && rm > 0))
            return false;
        L product = rp * rm;
        return product + eps * (1 + product + threshold + cgcEnergy() * cgcEnergy()) >= threshold;
    }
};
