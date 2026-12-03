#pragma once

// Map the physical FSR stop to the native candidate cutoff setting.
#include "Pythia8/Settings.h"
#include <algorithm>

namespace cgc8 {

// The physical stop is passed separately to TimeShower::pTnext.
inline double fsrCandidateCutoff(Pythia8::Settings &settings, double stop) {
    const auto entries = settings.getParmMap("timeshower:ptmin");
    const auto &cutoff = entries.at("timeshower:ptmin");
    return cutoff.hasMax ? std::min(stop, cutoff.valMax) : stop;
}

} // namespace cgc8

// Close small numerical four-momentum residuals in native FSR candidates.
#include "event.hpp"
#include <array>

namespace cgc8 {
inline double projectRoundoff(Pythia8::Event &, const std::vector<int> &,
                              const std::array<long double, 4> &);
// Deterministic numerical closure of a native local FSR candidate. Its raw
// vectors and correction must be retained. This never permits a conservation
// failure in the physical event, and never alters an installed PYTHIA source.
inline double closeFSRRoundoff(Pythia8::Event &event, int old) {
    std::vector<int> daughters;
    int rec = -1;
    for (int i = old; i < event.size(); ++i) {
        int s = event[i].statusAbs();
        if (s == 51)
            daughters.push_back(i);
        if (s == 52 || s == 53) {
            if (rec != -1)
                throw std::runtime_error("Nonlocal native FSR recoiler");
            rec = i;
        }
    }
    if (daughters.size() != 2 || rec < 0)
        throw std::runtime_error("Unsupported native FSR projection topology");
    int parent = event[daughters[0]].mother1();
    if (parent != event[daughters[1]].mother1())
        throw std::runtime_error("FSR projection parent mismatch");
    bool initial = event[rec].statusAbs() == 53;
    int oldRec = initial ? event[rec].daughter1() : event[rec].mother1();
    if (oldRec <= 0 || oldRec >= old)
        throw std::runtime_error("FSR projection missing prebranch recoiler");
    std::array<long double, 4> target{};
    auto add = [&](const Pythia8::Vec4 &p, int sign) {
        target[0] += sign * (long double)p.e();
        target[1] += sign * (long double)p.px();
        target[2] += sign * (long double)p.py();
        target[3] += sign * (long double)p.pz();
    };
    add(event[parent].p(), 1);
    if (initial) {
        add(event[rec].p(), 1);
        add(event[oldRec].p(), -1);
    } else {
        add(event[oldRec].p(), 1);
        daughters.push_back(rec);
    }
    return projectRoundoff(event, daughters, target);
}

inline double projectRoundoff(Pythia8::Event &event, const std::vector<int> &daughters,
                              const std::array<long double, 4> &target) {
    std::vector<std::array<long double, 3>> p;
    std::vector<Pythia8::Vec4> raw;
    std::vector<long double> mass;
    for (int i : daughters) {
        raw.push_back(event[i].p());
        p.push_back({event[i].px(), event[i].py(), event[i].pz()});
        mass.push_back(event[i].m());
    }
    const long double scale = std::max(1.L, std::abs(target[0]));
    long double rawResidual = 0;
    for (int k = 0; k < 4; ++k) {
        long double value = 0;
        for (auto v : raw)
            value += k == 0 ? v.e() : k == 1 ? v.px() : k == 2 ? v.py() : v.pz();
        rawResidual = std::max(rawResidual, std::abs(value - target[k]));
    }
    if (rawResidual > 1e-9L * scale)
        throw std::runtime_error("Native FSR mismatch exceeds numerical projection support");
    bool done = false;
    for (int iteration = 0; iteration < 64; ++iteration) {
        std::array<long double, 3> dp{target[1], target[2], target[3]}, vsum{};
        long double de = target[0], v2sum = 0;
        std::vector<std::array<long double, 3>> velocity;
        for (size_t i = 0; i < p.size(); ++i) {
            long double E = std::sqrt(mass[i] * mass[i] + p[i][0] * p[i][0] + p[i][1] * p[i][1] +
                                      p[i][2] * p[i][2]);
            if (!(E > 0))
                throw std::runtime_error("FSR projection nonpositive daughter energy");
            de -= E;
            std::array<long double, 3> v{};
            for (int k = 0; k < 3; ++k) {
                dp[k] -= p[i][k];
                v[k] = p[i][k] / E;
                vsum[k] += v[k];
                v2sum += v[k] * v[k];
            }
            velocity.push_back(v);
        }
        long double residual = std::abs(de);
        for (auto x : dp)
            residual = std::max(residual, std::abs(x));
        if (residual < 8 * std::numeric_limits<long double>::epsilon() * scale) {
            done = true;
            break;
        }
        long double n = p.size(), numerator = de, denominator = v2sum;
        for (int k = 0; k < 3; ++k) {
            numerator -= dp[k] * vsum[k] / n;
            denominator -= vsum[k] * vsum[k] / n;
        }
        if (!(denominator > 1e-24L))
            throw std::runtime_error("Degenerate native FSR projection");
        long double b = numerator / denominator;
        for (size_t i = 0; i < p.size(); ++i)
            for (int k = 0; k < 3; ++k)
                p[i][k] += (dp[k] - b * vsum[k]) / n + b * velocity[i][k];
    }
    if (!done)
        throw std::runtime_error("Native FSR roundoff projection did not converge");
    double correction = 0;
    std::array<long double, 4> sum{};
    for (size_t j = 0; j < p.size(); ++j) {
        auto v = p[j];
        long double E = std::sqrt(mass[j] * mass[j] + v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        Pythia8::Vec4 q{double(v[0]), double(v[1]), double(v[2]), double(E)};
        correction = std::max(correction, maximum(q - raw[j]));
        event[daughters[j]].p(q);
        sum[0] += q.e();
        sum[1] += q.px();
        sum[2] += q.py();
        sum[3] += q.pz();
    }
    if (correction > 1e-9L * scale)
        throw std::runtime_error("Native FSR roundoff correction exceeds declared support");
    for (int k = 0; k < 4; ++k)
        if (std::abs(sum[k] - target[k]) > 1e-12L * scale)
            throw std::runtime_error("Projected FSR fails original conservation gate");
    return correction;
}

inline double closeISRRoundoff(Pythia8::Event &event, int incoming,
                               const Pythia8::Vec4 &virtualTarget) {
    std::vector<int> finals;
    for (int i = 5; i < event.size(); ++i)
        if (event[i].isFinal())
            finals.push_back(i);
    if (finals.size() < 2 || incoming < 3)
        throw std::runtime_error("ISR projection requires resolved physical final state");
    auto a = event[incoming].p();
    std::array<long double, 4> target{
        (long double)a.e() + virtualTarget.e(), (long double)a.px() + virtualTarget.px(),
        (long double)a.py() + virtualTarget.py(), (long double)a.pz() + virtualTarget.pz()};
    return projectRoundoff(event, finals, target);
}
} // namespace cgc8
