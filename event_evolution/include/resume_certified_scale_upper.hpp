// Pure support enclosure: never changes a physical kernel or cutoff.
#pragma once
#include <queue>
// Put a=x*sqrt(s), q=(1-z)*mu, t=z*mu. Then r-=a*q/t,
// r+=q*t/a, and the target-hemisphere condition gives t<=a.
// For fixed q the lowest possible hard energy has q parallel K.
// On q in [l,h], E_min=sqrt(A2+distance(|K|,[l,h])^2).
// With P=Cp-E_min and M=Cm-E_min, enlarged positive budgets require
// (P-q*t/a)(M-a*q/t)>=theta. Its upper t root is
// a*(S+sqrt(S^2-4*P*M*q^2))/(2*M*q), S=P*M+q^2-theta.
// On q<=sqrt(P*M)-sqrt(theta), this root decreases with q:
// both (P*M-theta)/q+q and its discriminant square root decrease.
// Therefore h+min(a,t_plus(l)) encloses the entire q interval.
// Subdivision budgets retain unresolved uppers; they never discard support.
inline double certifiedScaleUpper(const RecoilSupport &s, double q0) {
    using L = long double;
    const L k = std::hypot(s.Kx, s.Ky), a = s.a;
    if (!(a > 0))
        return double(s.cap + a + s.guard(a));
    const L ql = std::max(0.L, L(q0) - s.guard(q0)), qh = L(s.cap) + s.guard(s.cap);
    if (qh < ql)
        return 0;
    auto enclosure = [&](L l, L h) -> L {
        const L closest = std::clamp(k, l, h), d = k - closest;
        L energy = std::sqrt(s.A2 + d * d);
        energy = std::max(0.L, energy - s.guard(energy));
        L P = s.Cp - energy, M = s.Cm - energy;
        P += s.guard(P);
        M += s.guard(M);
        if (!(P > 0 && M > 0))
            return -1;
        const L product = P * M, root = std::sqrt(product), threshold = std::max(0.L, s.threshold);
        if (l > root - std::sqrt(threshold) + s.guard(root))
            return -1;
        if (l <= s.guard(l))
            return h + a + s.guard(h + a);
        const L S = product + l * l - threshold;
        if (S < 0)
            return -1;
        const L disc = S * S - 4 * product * l * l;
        const L discGuard = RecoilSupport::eps * (1 + S * S + 4 * product * l * l);
        if (disc < -discGuard)
            return -1;
        L t = a * (S + std::sqrt(std::max(0.L, disc) + discGuard)) / (2 * M * l);
        t += s.guard(t);
        const L value = h + std::min(a + s.guard(a), t);
        return value + s.guard(value);
    };
    struct Cell {
        L l, h, u;
        bool operator<(const Cell &b) const {
            return u < b.u;
        }
    };
    std::priority_queue<Cell> pending;
    L first = enclosure(ql, qh);
    if (first < 0)
        return 0;
    pending.push({ql, qh, first});
    L best = 0;
    for (int visited = 0; visited < 8192 && !pending.empty(); ++visited) {
        auto cell = pending.top();
        if (cell.u <= best + 1e-7L * (1 + std::abs(best)))
            break;
        pending.pop();
        const L middle = (cell.l + cell.h) / 2;
        best = std::max(best, enclosure(middle, middle));
        if (!(cell.l < middle && middle < cell.h)) {
            best = std::max(best, cell.u);
            continue;
        }
        for (auto interval : {std::pair<L, L>{cell.l, middle}, {middle, cell.h}}) {
            L upper = enclosure(interval.first, interval.second);
            if (upper >= best)
                pending.push({interval.first, interval.second, upper});
        }
    }
    L upper = best;
    if (!pending.empty())
        upper = std::max(upper, pending.top().u);
    upper += s.guard(upper);
    return std::nextafter(double(upper), std::numeric_limits<double>::infinity());
}
