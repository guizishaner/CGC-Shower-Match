// Define shower history, emission and veto-trial records and their serialization.
#pragma once
#include "runtime_parameters.hpp"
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
