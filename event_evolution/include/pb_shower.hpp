#pragma once

// PB shower: the azimuthal proposal, the evolution clock and the angular-ordered evolution
// with target density ratios and a descending veto.
#include "event.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace incoming {

// Uniform azimuthal proposal on [low, high].
struct PBAngularProposal {
    double integral(double low, double high) const { return high - low; }
    double sample(double low, double high, double u) const { return low + (high - low) * u; }
};

// Advance the shower veto clock in logarithmic evolution time.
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

// Conditional angular-ordered PB with target density ratios and descending veto.
// Light-cone reconstruction follows the DIS shower convention.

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
} // namespace tmdshower
