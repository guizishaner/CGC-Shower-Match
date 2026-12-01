// Evaluate the PB recoil budget at multiprecision close to a phase-space boundary.
#include "runtime_parameters.hpp"
// High-precision evaluation of the common-recoil and beam-budget map.
#pragma once
#include <boost/multiprecision/cpp_dec_float.hpp>
#include <deque>
using MP = boost::multiprecision::number<boost::multiprecision::cpp_dec_float<200>,
                                         boost::multiprecision::et_off>;
inline MP mpExact(double d) {
    if (d == 0)
        return MP(0);
    int e = 0;
    double f = std::frexp(std::abs(d), &e);
    MP v = MP(std::uint64_t(std::ldexp(f, 53))) * pow(MP(2), e - 53);
    return d < 0 ? -v : v;
}
inline std::string mpText(const MP &v) {
    return v.str(185, std::ios_base::scientific);
}
inline MP mpAbs(const MP &x) {
    return x < 0 ? -x : x;
}
inline MP mpMax(const MP &a, const MP &b) {
    return a > b ? a : b;
}
inline MP mpMin(const MP &a, const MP &b) {
    return a < b ? a : b;
}
inline MP mpPad(const MP &x) {
    return pow(MP(10), -170) * (1 + mpAbs(x));
}

// Conservative decimal-interval arithmetic. Every operation expands by >10^20
// times the 200-digit arithmetic unit, including transcendental evaluations.
// This numerical guard is retained explicitly, never used as a physical cut.
struct MPI {
    MP l, h;
    MPI() : l(0), h(0) {}
    MPI(int x) : l(x), h(x) {}
    MPI(MP x) : l(x), h(x) {}
    MPI(MP a, MP b) : l(a), h(b) {
        if (a > b)
            throw std::runtime_error("Reversed MP interval");
    }
    static MPI outward(MP l, MP h) {
        return MPI(l - mpPad(l), h + mpPad(h));
    }
    friend MPI operator+(const MPI &a, const MPI &b) {
        return outward(a.l + b.l, a.h + b.h);
    }
    friend MPI operator-(const MPI &a, const MPI &b) {
        return outward(a.l - b.h, a.h - b.l);
    }
    friend MPI operator-(const MPI &a) {
        return MPI(-a.h, -a.l);
    }
    friend MPI operator*(const MPI &a, const MPI &b) {
        MP p[4] = {a.l * b.l, a.l * b.h, a.h * b.l, a.h * b.h}, lo = p[0], hi = p[0];
        for (auto v : p) {
            lo = mpMin(lo, v);
            hi = mpMax(hi, v);
        }
        return outward(lo, hi);
    }
    friend MPI operator/(const MPI &a, const MPI &b) {
        if (b.l <= 0 && b.h >= 0)
            throw std::runtime_error("MP interval divides by zero");
        return a * outward(MP(1) / b.h, MP(1) / b.l);
    }
};
inline MPI mpSqr(const MPI &a) {
    MP lo = a.l <= 0 && a.h >= 0 ? MP(0) : mpMin(a.l * a.l, a.h * a.h),
       hi = mpMax(a.l * a.l, a.h * a.h);
    auto v = MPI::outward(lo, hi);
    v.l = mpMax(0, v.l);
    return v;
}
inline MPI mpSqrt(const MPI &a) {
    if (a.h < 0)
        throw std::runtime_error("Negative interval sqrt");
    return MPI::outward(sqrt(mpMax(0, a.l)), sqrt(a.h));
}
inline MPI mpSinSmall(const MPI &a) {
    if (a.l < MP("-0.2") || a.h > MP("0.2"))
        throw std::runtime_error("Unproved sine interval range");
    return MPI::outward(sin(a.l), sin(a.h));
}
inline MPI mpCosSmall(const MPI &a) {
    MP r = mpMax(mpAbs(a.l), mpAbs(a.h));
    if (r > MP("0.2"))
        throw std::runtime_error("Unproved cosine interval range");
    MP hi = a.l <= 0 && a.h >= 0 ? MP(1) : mpMax(cos(a.l), cos(a.h));
    return MPI::outward(cos(r), hi);
}
inline MP mpAbsUpper(const MPI &a) {
    return mpMax(mpAbs(a.l), mpAbs(a.h));
}

struct MPFour {
    MP e, x, y, z;
};
inline MPFour mpFour(const Pythia8::Vec4 &p) {
    return {mpExact(p.e()), mpExact(p.px()), mpExact(p.py()), mpExact(p.pz())};
}
inline MPFour operator+(const MPFour &a, const MPFour &b) {
    return {a.e + b.e, a.x + b.x, a.y + b.y, a.z + b.z};
}
inline MPFour operator-(const MPFour &a, const MPFour &b) {
    return {a.e - b.e, a.x - b.x, a.y - b.y, a.z - b.z};
}
inline MP mpDot(const MPFour &a, const MPFour &b) {
    return a.e * b.e - a.x * b.x - a.y * b.y - a.z * b.z;
}

struct MPRealEmission {
    MPFour p;
    MP z, mu, xBefore, xAfter;
    static MPRealEmission lift(const incoming::Emission &e) {
        return {mpFour(e.p), mpExact(e.z), mpExact(e.scale), mpExact(e.xBefore), mpExact(e.xAfter)};
    }
};
struct MPShape {
    MP m, f, kx, ky;
};

struct MPBudget {
    const PhysicalBudget &native;
    std::vector<MPFour> oldLegs;
    std::vector<MP> masses;
    std::vector<MPShape> a, b;
    std::vector<MPRealEmission> emissions;
    MP E0 = 0, X0 = 0, Y0 = 0, Z0 = 0, mass2 = 0, ax = 0, ay = 0, bx = 0, by = 0, theta = 0, ma = 0,
       mb = 0;
    MPFour other{0, 0, 0, 0};
    MP maxShapeRepresentationCorrection = 0;
    MPBudget(const PhysicalBudget &n, const incoming::Chain &prefix) : native(n) {
        for (auto leg : n.legs) {
            MP m = mpExact(leg.m);
            auto p = mpFour(leg.p);
            p.e = sqrt(m * m + p.x * p.x + p.y * p.y + p.z * p.z);
            oldLegs.push_back(p);
            masses.push_back(m);
            E0 += p.e;
            X0 += p.x;
            Y0 += p.y;
            Z0 += p.z;
        }
        mass2 = E0 * E0 - X0 * X0 - Y0 * Y0 - Z0 * Z0;
        if (!(mass2 > 0))
            throw std::runtime_error("This MP boundary adapter requires a timelike original group");
        for (int i : n.other)
            other = other + mpFour(cgc8::momentum(n.original[i]));
        ax = mpExact(n.ax);
        ay = mpExact(n.ay);
        bx = -X0 - other.x - ax;
        by = -Y0 - other.y - ay;
        auto shape = [&](const std::vector<cgc8::BeamBudgetLeg> &rr, std::vector<MPShape> &out) {
            MP norm = 0, sx = 0, sy = 0;
            for (auto r : rr)
                norm += mpExact(r.share);
            for (std::size_t i = 0; i < rr.size(); ++i) {
                auto r = rr[i];
                MP kx = mpExact(r.kx), ky = mpExact(r.ky);
                if (i + 1 == rr.size()) {
                    maxShapeRepresentationCorrection = mpMax(maxShapeRepresentationCorrection,
                                                             mpMax(mpAbs(kx + sx), mpAbs(ky + sy)));
                    kx = -sx;
                    ky = -sy;
                }
                out.push_back({mpExact(r.mass), mpExact(r.share) / norm, kx, ky});
                sx += kx;
                sy += ky;
            }
        };
        shape(n.a, a);
        shape(n.b, b);
        if (maxShapeRepresentationCorrection > MP("1e-13"))
            throw std::runtime_error(
                "MP internal-kT representation correction exceeds existing shape gate");
        auto tm = [](const std::vector<MPShape> &rr, MP x, MP y) {
            MP s = 0;
            for (auto r : rr) {
                MP px = x / MP(rr.size()) + r.kx, py = y / MP(rr.size()) + r.ky;
                s += (r.m * r.m + px * px + py * py) / r.f;
            }
            return s;
        };
        ma = tm(a, ax, ay);
        mb = tm(b, bx, by);
        theta = pow(sqrt(ma) + sqrt(mb), 2);
        for (auto e : prefix.emissions)
            emissions.push_back(MPRealEmission::lift(e));
    }
    MPFour emitted() const {
        MPFour s{0, 0, 0, 0};
        for (auto e : emissions)
            s = s + e.p;
        return s;
    }
    std::vector<Row> mapped() const {
        auto Q = emitted();
        MP x = X0 - Q.x, y = Y0 - Q.y, z = Z0, M = sqrt(mass2),
           energy = sqrt(mass2 + x * x + y * y + z * z);
        MPFour old{E0, X0, Y0, Z0}, now{energy, x, y, z};
        auto rows = native.original;
        auto set = [](Row &r, const MPFour &p) {
            r["E"] = mpText(p.e);
            r["px"] = mpText(p.x);
            r["py"] = mpText(p.y);
            r["pz"] = mpText(p.z);
        };
        for (std::size_t i = 0; i < oldLegs.size(); ++i) {
            auto p = oldLegs[i];
            MP star = mpDot(old, p) / M, c = (p.e + star) / (E0 + M);
            MP sx = p.x - X0 * c, sy = p.y - Y0 * c, sz = p.z - Z0 * c,
               d = x * sx + y * sy + z * sz, v = (star + d / (energy + M)) / M;
            MPFour moved{(energy * star + d) / M, sx + x * v, sy + y * v, sz + z * v};
            set(rows[native.group[i]], moved);
            if (mpAbs(mpDot(moved, moved) - masses[i] * masses[i]) > MP("1e-130"))
                throw std::runtime_error("MP common boost lost a mass shell");
        }
        MPFour R = MPFour{cgcEnergy(), 0, 0, 0} - now - Q - other;
        MP rp = R.e + R.z, rm = R.e - R.z, c = rp * rm + ma - mb, D = c * c - 4 * rp * rm * ma;
        if (!(rp > 0 && rm > 0 && D > 0))
            throw std::runtime_error("MP final beam-budget support is not positive");
        MP U = (c + sqrt(D)) / (2 * rm), V = rm - ma / U;
        if (!(U > 0 && V > 0))
            throw std::runtime_error("MP final LC budgets");
        auto fill = [&](const std::vector<MPShape> &rr, const std::vector<int> &ids, MP netx,
                        MP nety, MP large, int sign) {
            for (std::size_t i = 0; i < rr.size(); ++i) {
                auto r = rr[i];
                MP px = netx / MP(rr.size()) + r.kx, py = nety / MP(rr.size()) + r.ky;
                MP l = r.f * large, s = (r.m * r.m + px * px + py * py) / l;
                set(rows[ids[i]], {(l + s) / 2, px, py, MP(sign) * (l - s) / 2});
            }
        };
        fill(a, native.ai, ax, ay, U, 1);
        fill(b, native.bi, bx, by, V, -1);
        return rows;
    }
};

struct MPGeometry {
    MP A2, Kx, Ky, K, a, Cp, Cm, theta, mu = 0, q = 0;
    explicit MPGeometry(const MPBudget &b, double x) {
        auto r = b.emitted();
        A2 = b.mass2 + b.Z0 * b.Z0;
        Kx = b.X0 - r.x;
        Ky = b.Y0 - r.y;
        K = sqrt(Kx * Kx + Ky * Ky);
        a = mpExact(x) * cgcEnergy();
        Cp = cgcEnergy() - b.Z0 - r.e - r.z - b.other.e - b.other.z;
        Cm = cgcEnergy() + b.Z0 - r.e + r.z - b.other.e + b.other.z;
        theta = b.theta;
    }
    struct Jet {
        MP g, gq, gmu, gqq, gqmu, A, B, C;
    };
    Jet jet(MP m, MP r) const {
        MP t = m - r, E = sqrt(A2 + (K - r) * (K - r)), Eq = (r - K) / E, Eqq = A2 / (E * E * E),
           P = Cp - E - r * t / a, N = Cm - E - a * r / t;
        MP Pq = -Eq - (m - 2 * r) / a, Nq = -Eq - a * m / (t * t), Pm = -r / a,
           Nm = a * r / (t * t);
        MP Pqq = -Eqq + 2 / a, Nqq = -Eqq - 2 * a * m / (t * t * t), Pqm = -1 / a,
           Nqm = a * (m + r) / (t * t * t);
        Jet j;
        j.g = P * N - theta;
        j.gq = Pq * N + P * Nq;
        j.gmu = Pm * N + P * Nm;
        j.gqq = Pqq * N + 2 * Pq * Nq + P * Nqq;
        j.gqmu = Pqm * N + Pq * Nm + Pm * Nq + P * Nqm;
        j.A = -j.gmu;
        j.B = -j.gqq;
        j.C = (P + N) * K * r / E;
        return j;
    }
    struct IJet {
        MPI g, gq, gmu, gqq, gqmu, gpp, gqp;
    };
    IJet interval(MPI m, MPI r, MPI phi) const {
        MPI k(K), aa(a), t = m - r, sv = mpSinSmall(phi), cv = mpCosSmall(phi);
        MPI E = mpSqrt(MPI(A2) + mpSqr(k - r) + MPI(2) * k * r * (MPI(1) - cv));
        MPI Eq = (r - k * cv) / E, Eqq = (MPI(A2) + mpSqr(k * sv)) / (E * E * E);
        MPI Ep = k * r * sv / E, Epp = k * r * cv / E - mpSqr(k * r * sv) / (E * E * E);
        MPI Eqp = k * sv / E - (r - k * cv) * k * r * sv / (E * E * E);
        MPI P = MPI(Cp) - E - r * t / aa, N = MPI(Cm) - E - aa * r / t;
        MPI Pq = -Eq - (m - MPI(2) * r) / aa, Nq = -Eq - aa * m / mpSqr(t), Pm = -r / aa,
            Nm = aa * r / mpSqr(t);
        MPI Pqq = -Eqq + MPI(2) / aa, Nqq = -Eqq - MPI(2) * aa * m / (t * t * t),
            Pqm = -MPI(1) / aa, Nqm = aa * (m + r) / (t * t * t);
        return {P * N - MPI(theta),
                Pq * N + P * Nq,
                Pm * N + P * Nm,
                Pqq * N + MPI(2) * Pq * Nq + P * Nqq,
                Pqm * N + Pq * Nm + Pm * Nq + P * Nqm,
                -Epp * (P + N) + MPI(2) * mpSqr(Ep),
                -Eqp * (P + N) - Ep * (Pq + Nq)};
    }
    MP physical(MP m, MP r, MP phi, MP *rp = nullptr, MP *rm = nullptr) const {
        MP t = m - r, s = sin(phi / 2), E = sqrt(A2 + (K - r) * (K - r) + 4 * K * r * s * s),
           P = Cp - E - r * t / a, N = Cm - E - a * r / t;
        if (rp)
            *rp = P;
        if (rm)
            *rm = N;
        return P * N - theta;
    }
    MP upperAt(MP r) const {
        MP E = sqrt(A2 + (K - r) * (K - r)), P = Cp - E, N = Cm - E;
        if (!(P > 0 && N > 0 && r > 0))
            return 0;
        MP product = P * N, S = product + r * r - theta, D = S * S - 4 * product * r * r;
        if (r > sqrt(product) - sqrt(theta) || D < 0 || S < 0)
            return 0;
        return r + mpMin(a, a * (S + sqrt(D)) / (2 * N * r));
    }
    bool seed(double q0, double limit) {
        double best = 0, where = 0;
        const int n = 8192;
        for (int i = 0; i <= n; ++i) {
            MP r = mpExact(q0) + mpExact(limit - q0) * i / n;
            double u = upperAt(r).convert_to<double>();
            if (u > best) {
                best = u;
                where = r.convert_to<double>();
            }
        }
        if (best == 0)
            return false;
        MP step = mpExact(limit - q0) / n, left = mpMax(mpExact(q0), mpExact(where) - step),
           right = mpMin(mpExact(limit), mpExact(where) + step);
        for (int i = 0; i < 60; ++i) {
            MP r1 = (2 * left + right) / 3, r2 = (left + 2 * right) / 3;
            if (upperAt(r1) < upperAt(r2))
                left = r1;
            else
                right = r2;
        }
        q = (left + right) / 2;
        mu = upperAt(q);
        return mu > q;
    }
    void solve() {
        for (int i = 0; i < 80; ++i) {
            auto j = jet(mu, q);
            MP D = j.gmu * j.gqq - j.gq * j.gqmu;
            if (D == 0)
                throw std::runtime_error("Singular MP apex solve");
            MP dm = (-j.g * j.gqq + j.gq * j.gq) / D, dq = (-j.gq * j.gmu + j.g * j.gqmu) / D;
            mu += dm;
            q += dq;
            if (mpMax(mpAbs(dm), mpAbs(dq)) < MP("1e-175"))
                return;
        }
        throw std::runtime_error("MP apex did not converge");
    }
    // Concavity of sqrt((Cp-E(q))(Cm-E(q)))-q-sqrt(theta) gives a
    // whole-q empty-support certificate whenever its tangent at q0 is negative.
    bool emptyCertificate(double q0, std::ostream &out) const {
        MP r = mpExact(q0), E = sqrt(A2 + (K - r) * (K - r)), P = Cp - E, N = Cm - E;
        if (!(P > 0 && N > 0))
            return false;
        MP f = sqrt(P * N) - r - sqrt(theta),
           slope = -(r - K) / E * (P + N) / (2 * sqrt(P * N)) - 1;
        out << "empty_tangent_f\t" << mpText(f) << "\nempty_tangent_slope\t" << mpText(slope)
            << '\n';
        return f < -MP("1e-120") && slope < -MP("1e-120");
    }
};
