// Advance the shower veto clock in logarithmic evolution time.
#pragma once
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
