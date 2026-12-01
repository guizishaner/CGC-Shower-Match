// Declare the angular-ordered PB evolution interface for retained histories.
#pragma once
#include "pb_angular_proposal.hpp"
// Conditional angular-ordered PB with target density ratios and descending veto.
// Light-cone reconstruction follows the DIS shower convention.
#include "incoming_types.hpp"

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
