#pragma once

// PhysicalBudget solves the hard-descendant recoil and the residual beam budget together;
// RecoilSupport bounds the kinematic support of a PB recoil proposal for that map.
#include "parameters.hpp"
#include "event_io.hpp"
#include "event.hpp"
#include "pb_shower.hpp"
#include "pb_density.hpp"
#include <queue>
#include <set>
using namespace Pythia8;
using cgc8::Row;
struct PhysicalBudget {
    std::vector<Row> original;
    std::vector<int> group, other, ai, bi;
    std::vector<cgc8::Leg> legs;
    std::vector<cgc8::BeamBudgetLeg> a, b;
    double ax = 0, ay = 0;
    explicit PhysicalBudget(std::vector<Row> input) : original(std::move(input)) {
        for (int i = 0; i < int(original.size()); ++i) {
            auto &r = original[i];
            auto v = cgc8::momentum(r);
            std::string role = r.at("origin");
            if (role == "remnant_projectile") {
                ai.push_back(i);
                ax += v.px();
                ay += v.py();
            } else if (role == "remnant_target")
                bi.push_back(i);
            else if (!r.count("recoil_group") || r.at("recoil_group") == "hard_descendants") {
                group.push_back(i);
                legs.push_back({v, std::stod(r.at("m"))});
            } else
                other.push_back(i);
        }
        auto shape = [&](const std::vector<int> &ids, int sign,
                         std::vector<cgc8::BeamBudgetLeg> &out) {
            if (ids.empty())
                throw std::runtime_error("PB recoil needs an explicit beam-budget profile");
            long double large = 0, x = 0, y = 0;
            for (int i : ids) {
                auto p = cgc8::momentum(original[i]);
                large += (long double)p.e() + sign * (long double)p.pz();
                x += p.px();
                y += p.py();
            }
            for (int i : ids) {
                auto &r = original[i];
                auto p = cgc8::momentum(r);
                out.push_back({std::stoi(r.at("pdg")), std::stoi(r.at("col")),
                               std::stoi(r.at("acol")), std::stod(r.at("m")),
                               double(((long double)p.e() + sign * (long double)p.pz()) / large),
                               double(p.px() - x / ids.size()), double(p.py() - y / ids.size()),
                               p});
            }
        };
        shape(ai, 1, a);
        shape(bi, -1, b);
        Vec4 sum;
        for (auto &r : original)
            sum += cgc8::momentum(r);
        if (group.empty() || cgc8::maximum(sum - Vec4(0, 0, 0, cgcEnergy())) / cgcEnergy() > 1e-12)
            throw std::runtime_error("Initial PB physical ledger gate");
    }
    bool mapped(const incoming::Chain &q, std::vector<Row> *output = nullptr) const {
        if (q.emissions.empty()) {
            if (output)
                *output = original;
            return true;
        }
        double qx = 0, qy = 0;
        Vec4 emitted;
        for (auto e : q.emissions) {
            qx += e.p.px();
            qy += e.p.py();
            emitted += e.p;
        }
        auto moved = cgc8::recoil(legs, -qx, -qy);
        Vec4 real = cgc8::total(moved) + emitted;
        for (int i : other)
            real += cgc8::momentum(original[i]);
        auto A = a, B = b;
        if (!cgc8::closeBeamBudget(A, B, Vec4(0, 0, 0, cgcEnergy()) - real, ax, ay))
            return false;
        if (output) {
            *output = original;
            for (size_t j = 0; j < group.size(); ++j)
                cgc8::setMomentum(output->at(group[j]), moved[j].p);
            for (size_t j = 0; j < ai.size(); ++j)
                cgc8::setMomentum(output->at(ai[j]), A[j].p);
            for (size_t j = 0; j < bi.size(); ++j)
                cgc8::setMomentum(output->at(bi[j]), B[j].p);
        }
        return true;
    }
};
// Conservative proposal support for the CURRENT common hard recoil map.
// Each accepted candidate satisfies the complete recoil and beam-budget map.
// Attach a PB gluon of momentum k to one of the two declared target boundary lines, the one with
// the smallest local string-mass increment; old real-real links survive. The chosen remnant end
// gets a new tag, which also replaces targetCol or targetAcol. Returns the gluon's {col, acol}.
inline std::pair<int, int> attachTargetColour(std::vector<Row> &rows, const Vec4 &k, int &targetCol,
                                              int &targetAcol, int &reserve) {
    struct Choice {
        int rem = -1, part = -1, tag = 0;
        bool remAnti = false;
        double cost = 0;
    };
    Choice best;
    best.cost = std::numeric_limits<double>::infinity();
    for (int r = 0; r < int(rows.size()); ++r)
        if (rows[r].at("origin") == "remnant_target")
            for (bool anti : {false, true}) {
                int tag = std::stoi(rows[r].at(anti ? "acol" : "col"));
                if (tag != targetCol && tag != targetAcol)
                    continue;
                for (int p = 0; p < int(rows.size()); ++p)
                    if (rows[p].at("origin").find("remnant_") != 0 &&
                        std::stoi(rows[p].at(anti ? "col" : "acol")) == tag) {
                        auto a = cgc8::momentum(rows[r]), b = cgc8::momentum(rows[p]);
                        double cost = (a + k).m2Calc() + (b + k).m2Calc() - (a + b).m2Calc();
                        if (cost < best.cost)
                            best = {r, p, tag, anti, cost};
                    }
            }
    if (best.rem < 0)
        throw std::runtime_error("PB target colour boundary unavailable");
    int tag = ++reserve;
    rows[best.rem][best.remAnti ? "acol" : "col"] = std::to_string(tag);
    if (targetCol == best.tag)
        targetCol = tag;
    if (targetAcol == best.tag)
        targetAcol = tag;
    return best.remAnti ? std::make_pair(tag, best.tag) : std::make_pair(best.tag, tag);
}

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

// Enclose the recoil phase space for a resumed PB proposal.
// Numerical proposal enclosures only. The exact physical callback is unchanged.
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

// Pure support enclosure: never changes a physical kernel or cutoff.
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
