#pragma once

// Define shower history, emission and veto-trial records and their serialization.
#include "parameters.hpp"
#include "Pythia8/Pythia.h"
#include <functional>
#include <stdexcept>
#include <vector>
#include <random>
#include <cmath>
#include <limits>
#include <sstream>
#include <iomanip>

namespace incoming {
constexpr double pi = 3.14159265358979323846;
struct Emission {
    int parent = 0, daughter = 0, emitted = 0, side = 0;
    int trial = 0, branch = 0;
    double z = 0, scale = 0, xBefore = 0, xAfter = 0, mass = 0;
    Pythia8::Vec4 p;
};
struct Chain {
    double seedX = 0, xEnd = 0;
    int idEnd = 0, trials = 0, vetoes = 0;
    std::vector<Emission> emissions, rejections;
};
struct KinematicVeto : std::runtime_error {
    using std::runtime_error::runtime_error;
};
using AcceptFn = std::function<bool(const Chain &)>;
// Candidate records retain the stopping-time prefix for exact continuation.
// NA marks quantities not generated after a veto; recording consumes no RNG.
struct Trial {
    int trial = 0, branch = 0, parent = 0, daughter = 0, emitted = 0;
    std::string reason;
    double clockTop = NAN, clock = NAN, latentLogOffset = NAN, scale = NAN, z = NAN;
    double xBefore = NAN, xAfter = NAN, kx = NAN, ky = NAN, kAfterX = NAN, kAfterY = NAN;
    double qx = NAN, qy = NAN, logBound = NAN, logNumerator = NAN, logDenominator = NAN;
    double acceptWeight = NAN, scaleResidual = NAN, zResidual = NAN;
    bool hasMomentum = false;
    Pythia8::Vec4 p;
};
using TrialSink = std::function<void(const Trial &)>;
inline void trialHeader(std::ostream &out) {
    out << "id\tside\ttrial\tbranch\tactive_child_branch\tdecision\tparent\tdaughter\temitted"
           "\tclock_top\tclock\tlatent_log_offset\tscale\tz\tx_before\tx_after"
           "\tk_before_x\tk_before_y\tk_after_x\tk_after_y\tqx\tqy\tE\tpx\tpy\tpz"
           "\tlog_bound\tlog_density_numerator\tlog_density_denominator\taccept_weight"
           "\tscale_CDF_residual\tz_CDF_residual\tendpoint_convention\n";
}
inline void writeTrial(std::ostream &out, const std::string &id, const char *side, const Trial &t) {
    out << id << '\t' << side << '\t' << t.trial << '\t' << t.branch << '\t' << t.branch - 1 << '\t'
        << t.reason << '\t' << t.parent << '\t' << t.daughter << '\t' << t.emitted;
    auto number = [&](double v) {
        out << '\t';
        if (std::isnan(v))
            out << "NA";
        else
            out << v;
    };
    for (double v : {t.clockTop, t.clock, t.latentLogOffset, t.scale, t.z, t.xBefore, t.xAfter,
                     t.kx, t.ky, t.kAfterX, t.kAfterY, t.qx, t.qy})
        number(v);
    for (double v : {t.p.e(), t.p.px(), t.p.py(), t.p.pz()})
        number(t.hasMomentum ? v : NAN);
    for (double v : {t.logBound, t.logNumerator, t.logDenominator, t.acceptWeight, t.scaleResidual,
                     t.zResidual})
        number(v);
    out << '\t'
        << (std::string(side) == "large" ? "offset_from_projectile_hard_endpoint"
                                         : "target_absolute_kT")
        << '\n';
    out.flush();
    if (!out)
        throw std::runtime_error("Cannot persist incoming trial history");
}
inline double uniform(std::mt19937_64 &rng) {
    return (double(rng() >> 11) + 0.5) / 9007199254740992.;
}
// The native PDF supplies the configured heavy-quark masses.
inline double &charmMass() {
    static double value = 1.3;
    return value;
}
inline double &bottomMass() {
    static double value = 4.75;
    return value;
}
inline void configureHeavyMasses(double charm, double bottom) {
    if (!(charm > 0 && bottom > charm && std::isfinite(charm) && std::isfinite(bottom)))
        throw std::runtime_error("Invalid PDF heavy-flavor masses");
    charmMass() = charm;
    bottomMass() = bottom;
}
inline double mass(int id) {
    return std::abs(id) == 4 ? charmMass() : std::abs(id) == 5 ? bottomMass() : 0.;
}
inline int charge3(int id) {
    if (id == 21)
        return 0;
    if (std::abs(id) > 5)
        throw std::runtime_error("Unsupported flavor");
    return (id > 0 ? 1 : -1) * (std::abs(id) % 2 == 0 ? 2 : -1);
}
inline Emission makeEmission(int b, int a, int c, int side, double x, double z, double scale,
                             double qx, double qy, double rootS) {
    Emission e;
    e.parent = b;
    e.daughter = a;
    e.emitted = c;
    e.side = side;
    e.z = z;
    e.scale = scale;
    e.xBefore = x;
    e.xAfter = x / z;
    e.mass = mass(c);
    double L = (1 - z) * e.xAfter * rootS, small = (qx * qx + qy * qy + e.mass * e.mass) / L;
    e.p = Pythia8::Vec4(qx, qy, side * (L - small) / 2, (L + small) / 2);
    return e;
}
// Adaptive Gauss-Legendre: comparing independent 8/16 point rules.
inline double gauss(const std::function<double(double)> &f, double a, double b, bool high) {
    static const double x8[] = {.1834346424956498, .5255324099163290, .7966664774136267,
                                .9602898564975363};
    static const double w8[] = {.3626837833783620, .3137066458778873, .2223810344533745,
                                .1012285362903763};
    static const double x16[] = {.09501250983763744, .2816035507792589, .4580167776572274,
                                 .6178762444026438,  .7554044083550030, .8656312023878318,
                                 .9445750230732326,  .9894009349916499};
    static const double w16[] = {.1894506104550685, .1826034150449236, .1691565193950025,
                                 .1495959888165767, .1246289712555339, .0951585116824928,
                                 .0622535239386479, .0271524594117541};
    const double *xs = high ? x16 : x8, *ws = high ? w16 : w8;
    int n = high ? 8 : 4;
    double mid = (a + b) / 2, h = (b - a) / 2, sum = 0;
    for (int i = 0; i < n; ++i) {
        double v = f(mid - h * xs[i]) + f(mid + h * xs[i]);
        if (!std::isfinite(v))
            throw std::runtime_error("Nonfinite quadrature");
        sum += ws[i] * v;
    }
    return h * sum;
}
inline double integrate(const std::function<double(double)> &f, double a, double b,
                        double abs = 1e-12, int depth = 0) {
    if (b <= a)
        return 0.;
    double l = gauss(f, a, b, false), h = gauss(f, a, b, true);
    if (std::abs(l - h) <= abs + 2e-10 * std::abs(h))
        return h;
    if (depth == 20) {
        std::ostringstream s;
        s << std::setprecision(17) << "Quadrature failed original tolerance: lo=" << a
          << " hi=" << b << " low=" << l << " high=" << h << " difference=" << std::abs(l - h)
          << " absolute_budget=" << abs << " relative_budget=" << 2e-10 * std::abs(h);
        throw std::runtime_error(s.str());
    }
    double c = (a + b) / 2;
    return integrate(f, a, c, abs / 2, depth + 1) + integrate(f, c, b, abs / 2, depth + 1);
}
} // namespace incoming

// Map hard and beam-budget momenta while preserving four-momentum and on-shell masses.
#include "Pythia8/Pythia.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

// Physical CGC adapter; no shower probability or event weight is defined here.
namespace cgc8 {
struct Leg {
    Pythia8::Vec4 p;
    double m;
};
inline Pythia8::Vec4 total(const std::vector<Leg> &legs) {
    long double e = 0, x = 0, y = 0, z = 0;
    for (const auto &q : legs) {
        e += q.p.e();
        x += q.p.px();
        y += q.p.py();
        z += q.p.pz();
    }
    return Pythia8::Vec4(double(x), double(y), double(z), double(e));
}
inline double maximum(const Pythia8::Vec4 &p) {
    return std::max({std::abs(p.e()), std::abs(p.px()), std::abs(p.py()), std::abs(p.pz())});
}

// LO-DIS common rest-frame boost, applied to the WHOLE declared subsystem.
// The vector passed here is already the physical shift (-sum PB qT for PB).
// PB real particles are retained separately and are not included in `legs`.
inline std::vector<Leg> recoil(const std::vector<Leg> &legs, double dx, double dy) {
    if (legs.empty())
        throw std::runtime_error("Empty recoil subsystem");
    if (dx == 0. && dy == 0.)
        return legs; // Exact no-emission identity, without a boost.
    auto out = legs;
    if (legs.size() == 1) {
        auto &q = out[0];
        double x = q.p.px() + dx, y = q.p.py() + dy, z = q.p.pz();
        q.p = Pythia8::Vec4(x, y, z, std::sqrt(q.m * q.m + x * x + y * y + z * z));
        return out;
    }
    auto old = total(legs);
    long double mass2 = 0;
    std::vector<std::vector<long double>> dots(legs.size(), std::vector<long double>(legs.size()));
    std::vector<long double> energy(legs.size());
    long double oldE = 0, oldX = 0, oldY = 0, oldZ = 0;
    // Evaluate pair dot products without cancellation in a forward system.
    for (size_t i = 0; i < legs.size(); ++i) {
        auto pi = legs[i].p;
        long double mi = legs[i].m;
        energy[i] = std::sqrt(mi * mi + (long double)pi.px() * pi.px() +
                              (long double)pi.py() * pi.py() + (long double)pi.pz() * pi.pz());
        oldE += energy[i];
        oldX += pi.px();
        oldY += pi.py();
        oldZ += pi.pz();
        dots[i][i] = mi * mi;
        mass2 += dots[i][i];
        for (size_t j = 0; j < i; ++j) {
            auto a = legs[i].p, b = legs[j].p;
            long double A = std::hypot(std::hypot((long double)a.px(), (long double)a.py()),
                                       (long double)a.pz());
            long double B = std::hypot(std::hypot((long double)b.px(), (long double)b.py()),
                                       (long double)b.pz());
            long double ma = legs[i].m, mb = legs[j].m, E = std::sqrt(A * A + ma * ma),
                        F = std::sqrt(B * B + mb * mb), dot = E * F;
            if (A > 0 && B > 0) {
                long double ux = a.px() / A - b.px() / B, uy = a.py() / A - b.py() / B,
                            uz = a.pz() / A - b.pz() / B;
                dot = (ma * ma * B * B + mb * mb * A * A + ma * ma * mb * mb) / (E * F + A * B) +
                      A * B * (ux * ux + uy * uy + uz * uz) / 2;
            }
            dots[i][j] = dots[j][i] = dot;
            mass2 += 2 * dot;
        }
    }
    long double x = oldX + dx, y = oldY + dy, z = oldZ;
    Pythia8::Vec4 next(double(x), double(y), double(z),
                       double(std::sqrt(mass2 + x * x + y * y + z * z)));
    if (mass2 > 1e-20L) {
        // The same canonical rest-frame boost as bstback(old);bst(next), but
        // without evaluating E^2-|P|^2 in double precision. For each leg use
        // E*=P.p/M=sum_j(p_j.p)/M, with stable on-shell pair dot products.
        long double mass = std::sqrt(mass2), newE = std::sqrt(mass2 + x * x + y * y + z * z);
        for (size_t i = 0; i < out.size(); ++i) {
            long double starE = 0;
            for (auto d : dots[i])
                starE += d;
            starE /= mass;
            long double c = (energy[i] + starE) / (oldE + mass);
            auto p = legs[i].p;
            long double sx = (long double)p.px() - oldX * c, sy = (long double)p.py() - oldY * c,
                        sz = (long double)p.pz() - oldZ * c;
            long double dot = x * sx + y * sy + z * sz, b = (starE + dot / (newE + mass)) / mass;
            out[i].p = Pythia8::Vec4(double(sx + x * b), double(sy + y * b), double(sz + z * b),
                                     double((newE * starE + dot) / mass));
        }
    } else {
        // A massless collinear multiparton subsystem has no rest frame. A common
        // null rotation plus longitudinal boost gives its massless limiting map.
        long double plus = (long double)old.e() + old.pz();
        if (!(plus > 0))
            throw std::runtime_error("Null recoil requires positive plus");
        long double ux = dx / plus, uy = dy / plus,
                    lambda = ((long double)next.e() + next.pz()) / plus;
        for (auto &q : out) {
            long double pp = (long double)q.p.e() + q.p.pz(), pm = (long double)q.p.e() - q.p.pz(),
                        qx = q.p.px(), qy = q.p.py();
            pm = (pm + 2 * (ux * qx + uy * qy) + pp * (ux * ux + uy * uy)) / lambda;
            qx += pp * ux;
            qy += pp * uy;
            pp *= lambda;
            q.p =
                Pythia8::Vec4(double(qx), double(qy), double((pp - pm) / 2), double((pp + pm) / 2));
        }
    }
    if (maximum(total(out) - next) > 1e-12 * std::max(1., next.e()))
        throw std::runtime_error("Common physical recoil fails momentum gate");
    return out;
}

struct BeamBudgetLeg {
    int id = 0, col = 0, acol = 0;
    double mass = 0, share = 0, kx = 0, ky = 0;
    Pythia8::Vec4 p;
};
// Colourless beam-budget records close the residual four-momentum. They never
// enter Lund fragmentation. The existing record tags remnant_projectile and
// remnant_target are retained for compatibility with stored PB histories.
// Normalized shares and zero-sum internal kT describe the budget partition.
inline long double transverseMass(std::vector<BeamBudgetLeg> &side, double tx, double ty) {
    if (side.empty())
        throw std::runtime_error("Empty beam-budget side");
    long double sum = 0;
    for (auto &q : side) {
        if (!(q.share > 0))
            throw std::runtime_error("Invalid beam-budget share");
        sum += q.share;
    }
    long double sx = 0, sy = 0, mass = 0;
    for (auto &q : side) {
        q.share /= double(sum);
        sx += q.kx;
        sy += q.ky;
    }
    if (std::max(std::abs(sx), std::abs(sy)) > 1e-12)
        throw std::runtime_error("Beam-budget internal kT is not zero-sum");
    for (auto &q : side) {
        double x = tx / side.size() + q.kx, y = ty / side.size() + q.ky;
        q.p = Pythia8::Vec4(x, y, 0, 0);
        mass += ((long double)q.mass * q.mass + (long double)x * x + (long double)y * y) / q.share;
    }
    return mass;
}
inline bool closeBeamBudget(std::vector<BeamBudgetLeg> &a, std::vector<BeamBudgetLeg> &b,
                          const Pythia8::Vec4 &remaining, double ax, double ay) {
    long double rp = (long double)remaining.e() + remaining.pz(),
                rm = (long double)remaining.e() - remaining.pz();
    if (!(rp > 0 && rm > 0))
        return false;
    long double A = transverseMass(a, ax, ay),
                B = transverseMass(b, remaining.px() - ax, remaining.py() - ay);
    long double c = rp * rm + A - B, disc = c * c - 4 * rp * rm * A;
    if (!(disc > 0))
        return false;
    long double X = (c + std::sqrt(disc)) / (2 * rm), Y = rm - A / X;
    if (!(X > 0 && Y > 0))
        return false;
    auto fill = [](std::vector<BeamBudgetLeg> &v, long double large, int sign) {
        for (auto &q : v) {
            long double l = q.share * large, x = q.p.px(), y = q.p.py(),
                        s = ((long double)q.mass * q.mass + x * x + y * y) / l;
            q.p = Pythia8::Vec4(double(x), double(y), double(sign * (l - s) / 2),
                                double((l + s) / 2));
        }
    };
    fill(a, X, 1);
    fill(b, Y, -1);
    Pythia8::Vec4 sum;
    for (auto &q : a)
        sum += q.p;
    for (auto &q : b)
        sum += q.p;
    if (maximum(sum - remaining) > 1e-12 * std::max(1., remaining.e()))
        throw std::runtime_error("Beam-budget closure numerical gate");
    return true;
}
} // namespace cgc8

// Geometry callbacks for the shared SimpleSpaceShower and SimpleTimeShower.
#include "Pythia8/Event.h"
#include "Pythia8/PartonSystems.h"
#include <utility>

bool cgcHardRecoilInstalled();
std::pair<double, double> cgcHardRecoilPair(const Pythia8::Event&, int);
int cgcTimeRecoilPartner(const Pythia8::Event&, const Pythia8::PartonSystems&,
                        int radiator, int nativeRecoiler, int tag, int sign);
