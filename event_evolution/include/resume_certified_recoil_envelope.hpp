// Enclose the recoil phase space for a resumed PB proposal.
#include "runtime_parameters.hpp"
// Numerical proposal enclosures only. The exact physical callback is unchanged.
#pragma once

// For f(q)=sqrt(A2+|K-q|^2), on |q|<=cap, its smallest Hessian eigenvalue
// is at least A2/[A2+(|K|+cap)^2]^(3/2). Thus
// f(q)>=E0-(|K|/E0)|q|+h|q|^2/2. Keeping q=(1-z)mu in this bound
// preserves its correlation with q+=mu^2*z*(1-z)/a across a time panel.
inline bool quadraticRecoilPossible(const RecoilSupport &s, double lo, double hi, double zl,
                                    double zh) {
    using L = long double;
    const L k = std::hypot(s.Kx, s.Ky), e0 = std::sqrt(s.A2 + k * k);
    if (!(e0 > 0 && s.a > 0))
        return true;
    const L down = std::max(0.L, e0 - s.guard(e0));
    if (!(down > 0))
        return true;
    const L v = k / down + RecoilSupport::eps;
    L h = s.A2 / std::pow(s.A2 + (k + s.cap) * (k + s.cap), 1.5L);
    h = std::max(0.L, h - RecoilSupport::eps * (1 + std::abs(h)));
    const L zhi = zh, zlo = zl, one = 1 - zhi;
    const L linear = v * (1 - zlo), qminus = h * one * one / 2;
    const L qplus = qminus + std::min(zlo * (1 - zlo), zhi * (1 - zhi)) / s.a;
    auto maximum = [&](L quadratic) {
        L mu = quadratic > 0 ? std::clamp(linear / (2 * quadratic), L(lo), L(hi)) : L(hi);
        L value = linear * mu - quadratic * mu * mu;
        return value + s.guard(value);
    };
    L minus = s.a * (1 - zhi) / zhi;
    minus = std::max(0.L, minus - s.guard(minus));
    L rp = s.Cp - down + maximum(qplus), rm = s.Cm - down - minus + maximum(qminus);
    rp += s.guard(rp);
    rm += s.guard(rm);
    if (!(rp > 0 && rm > 0))
        return false;
    const L product = rp * rm;
    return product + RecoilSupport::eps *
                         (1 + std::abs(product) + s.threshold + cgcEnergy() * cgcEnergy()) >=
           s.threshold;
}

inline bool certifiedRecoilPossible(const RecoilSupport &s, double lo, double hi, double zl,
                                    double zh, double pl, double ph) {
    return s.possible(lo, hi, zl, zh, pl, ph) && quadraticRecoilPossible(s, lo, hi, zl, zh);
}

inline std::vector<std::pair<double, double>> certifiedRecoilIntervals(const RecoilSupport &s,
                                                                       double lo, double hi) {
    auto pending = s.intervals(lo, hi);
    std::vector<std::pair<double, double>> keep;
    std::size_t visited = 0;
    while (!pending.empty()) {
        auto interval = pending.back();
        pending.pop_back();
        const double l = interval.first, h = interval.second;
        ++visited;
        if (!certifiedRecoilPossible(s, lo, hi, l, h, 0, 2 * incoming::pi))
            continue;
        // Reaching either budget retains the whole conservative interval. It
        // never means no emission and never discards an untested phase-space cell.
        if (h - l <= 1e-7 || visited >= 8192) {
            keep.push_back(interval);
            continue;
        }
        const double middle = .5 * (l + h);
        if (!(l < middle && middle < h)) {
            keep.push_back(interval);
            continue;
        }
        pending.push_back({l, middle});
        pending.push_back({middle, h});
    }
    std::sort(keep.begin(), keep.end());
    std::vector<std::pair<double, double>> merged;
    for (auto p : keep) {
        if (!merged.empty() && p.first <= merged.back().second)
            merged.back().second = std::max(merged.back().second, p.second);
        else
            merged.push_back(p);
    }
    return merged;
}
