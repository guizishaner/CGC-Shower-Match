#pragma once

// Represent the azimuthal proposal and its inverse cumulative distribution for PB trials.
#include "event.hpp"

namespace incoming {

// The fallback majorant multiplies the existing z proposal by sqrt(pi/delta),
// where delta is the angular distance to the direction opposite the current kT.
// Its inverse CDF is linear in sign(phi-pole)*sqrt(abs(phi-pole)).
struct PBAngularProposal {
    double pole = std::numeric_limits<double>::quiet_NaN();

    bool singular() const { return std::isfinite(pole); }

    static double coordinate(double delta) {
        return std::copysign(std::sqrt(std::abs(delta)), delta);
    }

    double integral(double low, double high) const {
        if (!singular())
            return high - low;
        const double a = low - pole, b = high - pole;
        const double roots = std::sqrt(std::abs(a)) + std::sqrt(std::abs(b));
        const double span = a * b <= 0 ? roots : (high - low) / roots;
        return 2 * std::sqrt(pi) * span;
    }

    double sample(double low, double high, double u) const {
        if (!singular())
            return low + (high - low) * u;
        const double a = coordinate(low - pole), b = coordinate(high - pole);
        const double y = a + (b - a) * u;
        const double phi = std::fma(y, std::abs(y), pole);
        if (phi == pole) {
            // Resolve floating-point ties when the open-interval draw rounds to the pole.
            const double edge = (pole - low > high - pole) ? low : high;
            return std::nextafter(pole, edge);
        }
        return phi;
    }

    double logWeight(double phi) const {
        if (!singular())
            return 0;
        return .5 * std::log(pi / std::abs(phi - pole));
    }
};

} // namespace incoming

// Advance the shower veto clock in logarithmic evolution time.
#include <cmath>
#include <limits>
#include <stdexcept>

namespace incoming {
// Retain every exponential waiting time in log space, including a waiting
// time smaller than one ulp of log(mu^2). Rendering a four-vector is separate
// from storing the strictly descending latent evolution coordinate. This
// never substitutes nextafter, a minimum step, or a no-emission decision.
class LogEvolutionClock {
    double anchor_, logOffset_ = -std::numeric_limits<double>::infinity();

  public:
    explicit LogEvolutionClock(double anchor) : anchor_(anchor) {}
    static LogEvolutionClock restore(double anchor, double offset) {
        LogEvolutionClock c(anchor);
        c.logOffset_ = offset;
        return c;
    }
    double logOffset() const {
        return logOffset_;
    }
    void advance(double logStep) {
        if (!std::isfinite(logStep))
            throw std::runtime_error("Nonfinite log waiting time");
        if (!std::isfinite(logOffset_)) {
            logOffset_ = logStep;
            return;
        }
        double hi = std::max(logOffset_, logStep), lo = std::min(logOffset_, logStep);
        logOffset_ = hi + std::log1p(std::exp(lo - hi));
    }
    bool reached(double stop) const {
        if (stop >= anchor_)
            return true;
        return logOffset_ >= std::log(anchor_ - stop);
    }
    double value() const {
        return anchor_ - std::exp(logOffset_);
    }
};
} // namespace incoming

// Declare the angular-ordered PB evolution interface and its veto callbacks.

// Conditional angular-ordered PB with target density ratios and descending veto.
// Light-cone reconstruction follows the DIS shower convention.
#include "event.hpp"

namespace tmdshower {
using NumberLogsFn = std::function<std::pair<double, double>(double, double, double, double, double)>;
using AlphaFn = std::function<double(double)>;
using ScaleUpperFn = std::function<double(const incoming::Chain &, double)>;
using NecessarySupportFn = std::function<bool(const incoming::Chain &)>;
struct EnvelopeTimePanelRequired : std::runtime_error {
    double score;
    explicit EnvelopeTimePanelRequired(double value)
        : std::runtime_error("Certified PB bound needs a narrower deterministic time panel"),
          score(value) {}
};
struct EnvelopeCell {
    double zlo, zhi, philo, phihi, logBound;
    double timeScore = 0;
    incoming::PBAngularProposal angular;
};
using EnvelopeFn = std::function<std::vector<EnvelopeCell>(double, double, double, double, double)>;
struct Config {
    double rootS = 1000, Q0 = 1, zMax = .99999;
    int maxBranch = 1000, maxTry = 200000; // maxTry is cumulative over the entire chain.
    bool firstOnly = false;
    // Zero leaves panel refinement unbounded; PB continuation stops after eight.
    int panelRefinementLimit = 0;
};
struct SavedPBPrefix {
    incoming::Chain chain;
    double mu = 0, kx = 0, ky = 0, anchor = 0, logOffset = 0;
    std::uint64_t rngCalls = 0;
};
class TMDShower {
    Config cfg_;
    NumberLogsFn numberLogs_;
    AlphaFn alpha_;
    NecessarySupportFn necessarySupport_;
    ScaleUpperFn scaleUpper_;
    EnvelopeFn envelope_;
    incoming::TrialSink trialSink_;
    std::mt19937_64 rng_;
    bool hasSavedPrefix_ = false;
    SavedPBPrefix savedPrefix_;

  public:
    double maxAcceptWeight = 0;
    int trialCount = 0, kinematicVetoes = 0;
    double maxLogEnvelope = 0, minLogWaiting = 0;
    int subUlpRenderedSteps = 0;
    TMDShower(Config cfg, NumberLogsFn density, AlphaFn alpha, unsigned seed,
              NecessarySupportFn necessary, EnvelopeFn envelope,
              incoming::TrialSink trialSink = {})
        : cfg_(cfg), numberLogs_(std::move(density)), alpha_(alpha),
          necessarySupport_(necessary), envelope_(envelope), trialSink_(trialSink), rng_(seed) {}
    void setScaleUpper(ScaleUpperFn fn) {
        scaleUpper_ = std::move(fn);
    }
    void restorePrefix(const SavedPBPrefix &s) {
        savedPrefix_ = s;
        hasSavedPrefix_ = true;
        rng_.discard(s.rngCalls);
    }
    incoming::Chain run(double x, double ktx, double kty, double muHard,
                        const incoming::AcceptFn &accept);
};
// Original DIS pair-recoil helper, with a timelike precondition instead of
// silently replacing a negative invariant mass by zero.
void applyRecoil(Pythia8::Vec4 &p1, Pythia8::Vec4 &p2, double Qx, double Qy);
} // namespace tmdshower
