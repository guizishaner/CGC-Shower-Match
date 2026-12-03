// Sample the angular-ordered PB history using the direct dipole density veto algorithm.
#include "pb_shower.hpp"
#include <algorithm>
#include <tuple>
#include <sstream>
#include <iomanip>
#include "pb_shower.hpp"

namespace tmdshower {
incoming::Chain TMDShower::run(double x, double ktx, double kty, double muHard,
                               const incoming::AcceptFn &accept) {
    using namespace incoming;
    Chain r;
    r.seedX = x;
    r.xEnd = x;
    r.idEnd = 21;
    if (!(x > 0 && x < 1))
        throw std::runtime_error("PB input outside x support");
    const double q02 = cfg_.Q0 * cfg_.Q0, almax = alpha_(q02);
    if (!(almax > 0 && std::isfinite(almax)))
        throw std::runtime_error("PB invalid alpha bound");
    double mu = muHard, kx = ktx, ky = kty;
    LogEvolutionClock clock(std::log(muHard * muHard / q02));
    if (hasSavedPrefix_) {
        r = savedPrefix_.chain;
        mu = savedPrefix_.mu;
        kx = savedPrefix_.kx;
        ky = savedPrefix_.ky;
        clock = LogEvolutionClock::restore(savedPrefix_.anchor, savedPrefix_.logOffset);
    }
    for (int nb = int(r.emissions.size()); nb < cfg_.maxBranch; ++nb) {
        const double xx = r.xEnd, minMu = cfg_.Q0 / (1 - xx);
        if (scaleUpper_) {
            const double upper = scaleUpper_(r, cfg_.Q0);
            if (!(upper >= 0 && std::isfinite(upper)))
                throw std::runtime_error("Invalid certified physical scale upper bound");
            if (upper < mu) {
                std::cerr << std::setprecision(17) << "CERTIFIED_EMPTY_SCALE_SKIP branch=" << nb
                          << " from=" << mu << " to=" << upper << " rng_consumed=0" << '\n';
                if (upper <= minMu)
                    return r;
                mu = upper;
                clock = LogEvolutionClock(2 * std::log(mu / cfg_.Q0));
            }
        }
        if (mu <= minMu)
            return r;
        const double tStop = 2 * std::log(minMu / cfg_.Q0);
        bool accepted = false;
        int used = 0;
        long zReject = 0, hemiReject = 0, necessaryReject = 0, weighted = 0;
        double expected = 0, lastRate = 0;
        auto budgetError = [&]() {
            std::ostringstream d;
            d << std::setprecision(17)
              << "PB partitioned veto trial budget exhausted: branch=" << nb << " x=" << xx
              << " mu=" << mu << " kx=" << kx << " ky=" << ky << " trials=" << r.trials
              << " vetoes=" << r.vetoes << " emitted=" << r.emissions.size()
              << " zReject=" << zReject << " hemiReject=" << hemiReject
              << " necessaryReject=" << necessaryReject << " weighted=" << weighted
              << " expected=" << expected << " lastLogRate=" << lastRate
              << " maxLogEnvelope=" << maxLogEnvelope << " latentLogOffset=" << clock.logOffset();
            return std::runtime_error(d.str());
        };
        while (!accepted) {
            if (r.trials >= cfg_.maxTry) {
                if (trialSink_) {
                    Trial failure;
                    failure.trial = r.trials;
                    failure.branch = nb;
                    failure.reason = "TOTAL_TRIAL_BUDGET_FAILURE";
                    failure.xBefore = xx;
                    trialSink_(failure);
                }
                throw budgetError();
            }
            const double hi = clock.value();
            if (hi <= tStop)
                return r;
            const double muHi = std::min(mu, cfg_.Q0 * std::exp(hi / 2));
            // Piecewise-constant certified envelopes in the existing log(mu^2)
            // coordinate. Band boundaries are numerical panels, not PS cuts.
            // Start a numerical band at the existing maximum width; the same
            // certified time-defect and cell-budget refinements still apply.
            double width = .125;
            double lo = 0, muLo = 0, top = 0, scaled = 0, logRate = 0;
            std::vector<EnvelopeCell> cells;
            std::vector<double> logs;
            int panelRefinements = 0;
            for (;;) {
                if (cfg_.panelRefinementLimit &&
                    ++panelRefinements > cfg_.panelRefinementLimit) {
                    throw std::runtime_error("PB_REQUIRES_BOUNDARY_COORDINATES");
                }
                lo = std::max(tStop, hi - width);
                muLo = cfg_.Q0 * std::exp(lo / 2);
                if (!(lo < hi))
                    throw std::runtime_error("PB numerical time panel cannot advance");
                try {
                    cells = envelope_(xx, kx, ky, muLo, muHi);
                } catch (const EnvelopeTimePanelRequired &required) {
                    // Same fixed kernel and budgets: refine only deterministic proposal time.
                    // No clock step or RNG is consumed until the certified cells are ready.
                    width *= std::clamp(2. / required.score, .125, .5);
                    continue;
                }
                logs.clear();
                top = -std::numeric_limits<double>::infinity();
                for (auto &c : cells) {
                    if (!(c.zlo >= xx && c.zhi > c.zlo && c.zhi < 1 && c.phihi > c.philo &&
                          std::isfinite(c.logBound) && c.timeScore >= 0 &&
                          std::isfinite(c.timeScore)))
                        throw std::runtime_error("PB malformed certified envelope cell");
                    const double I = std::log((1 - c.zlo) / (1 - c.zhi)) + std::log(c.zhi / c.zlo) +
                                     1 / c.zlo - 1 / c.zhi;
                    double v = std::log(almax / (2 * pi) * 6 * I * c.angular.integral(c.philo, c.phihi) / (2 * pi)) +
                               c.logBound;
                    logs.push_back(v);
                    top = std::max(top, v);
                }
                if (cells.empty())
                    break;
                scaled = 0;
                double timeScore = 0;
                for (std::size_t j = 0; j < logs.size(); ++j) {
                    scaled += std::exp(logs[j] - top);
                    if (logs[j] >= top - 24.)
                        timeScore = std::max(timeScore, cells[j].timeScore);
                }
                logRate = top + std::log(scaled);
                // Refine deterministic proposal panels ONLY when a steep time bound
                // would waste many veto trials. Cells and exact thinning are retained.
                // This consumes no RNG and changes no kernel/cutoff/trial budget.
                if (logRate + std::log(hi - lo) <= std::log(64.) || timeScore <= 2.)
                    break;
                width *= std::clamp(2. / timeScore, .125, .5);
            }
            if (cells.empty()) {
                clock = LogEvolutionClock(lo);
                mu = muLo;
                continue;
            }
            lastRate = logRate;
            maxLogEnvelope = std::max(maxLogEnvelope, logRate);
            bool nextBand = false;
            while (!accepted && !nextBand) {
                if (r.trials >= cfg_.maxTry) {
                    if (trialSink_) {
                        Trial failure;
                        failure.trial = r.trials;
                        failure.branch = nb;
                        failure.reason = "TOTAL_TRIAL_BUDGET_FAILURE";
                        failure.xBefore = xx;
                        trialSink_(failure);
                    }
                    throw budgetError();
                }
                ++used;
                ++trialCount;
                ++r.trials;
                Trial trace;
                trace.trial = r.trials;
                trace.branch = nb;
                trace.parent = trace.daughter = trace.emitted = 21;
                trace.clockTop = clock.value();
                trace.xBefore = xx;
                trace.kx = kx;
                trace.ky = ky;
                auto log = [&](const char *reason) {
                    trace.reason = reason;
                    if (trialSink_)
                        trialSink_(trace);
                };
                const double logWait = std::log(-std::log(uniform(rng_))) - logRate;
                minLogWaiting = std::min(minLogWaiting, logWait);
                clock.advance(logWait);
                trace.clock = clock.value();
                trace.latentLogOffset = clock.logOffset();
                if (clock.reached(lo)) {
                    // The old band's exponential overshoot is discarded at an exact
                    // deterministic boundary. Independent waiting in the next band
                    // is the standard memoryless piecewise-intensity veto process.
                    log("TIME_PANEL_BOUNDARY");
                    clock = LogEvolutionClock(lo);
                    mu = muLo;
                    nextBand = true;
                    continue;
                }
                const double newt = clock.value();
                if (newt == hi)
                    ++subUlpRenderedSteps;
                const double muNew = std::min(muHi, cfg_.Q0 * std::exp(newt / 2)),
                             mu2 = muNew * muNew;
                trace.scale = muNew;
                double pick = uniform(rng_) * scaled;
                std::size_t idx = 0;
                for (; idx + 1 < logs.size() && pick >= std::exp(logs[idx] - top); ++idx)
                    pick -= std::exp(logs[idx] - top);
                const auto &c = cells[idx];
                trace.logBound = c.logBound;
                const double I1 = std::log((1 - c.zlo) / (1 - c.zhi)), I2 = std::log(c.zhi / c.zlo),
                             I3 = 1 / c.zlo - 1 / c.zhi;
                const double choose = uniform(rng_) * (I1 + I2 + I3), u = uniform(rng_);
                const double z = choose < I1
                                     ? 1 - (1 - c.zlo) * std::pow((1 - c.zhi) / (1 - c.zlo), u)
                                 : choose < I1 + I2 ? c.zlo * std::pow(c.zhi / c.zlo, u)
                                                    : 1 / (1 / c.zlo - u * I3);
                trace.z = z;
                trace.xAfter = xx / z;
                if (z <= xx || z >= 1 - cfg_.Q0 / muNew) {
                    log("RESOLUTION_VETO");
                    ++zReject;
                    continue;
                }
                const double qc = (1 - z) * muNew,
                             phi = c.angular.sample(c.philo, c.phihi, uniform(rng_)),
                             qx = qc * std::cos(phi), qy = qc * std::sin(phi), xn = xx / z;
                trace.qx = qx;
                trace.qy = qy;
                trace.kAfterX = kx + qx;
                trace.kAfterY = ky + qy;
                if (!(xn < 1 && (1 - z) * xn * cfg_.rootS >= qc)) {
                    log("HEMISPHERE_VETO");
                    ++hemiReject;
                    continue;
                }
                Chain proposed = r;
                proposed.emissions.push_back(
                    makeEmission(21, 21, 21, -1, xx, z, muNew, qx, qy, cfg_.rootS));
                proposed.xEnd = xn;
                proposed.emissions.back().trial = r.trials;
                proposed.emissions.back().branch = nb;
                trace.p = proposed.emissions.back().p;
                trace.hasMomentum = true;
                if (necessarySupport_ && !necessarySupport_(proposed)) {
                    log("NECESSARY_SUPPORT_VETO");
                    ++necessaryReject;
                    continue;
                }
                std::tie(trace.logNumerator, trace.logDenominator) = numberLogs_(
                    xx, kx * kx + ky * ky, xn, std::pow(kx + qx, 2) + std::pow(ky + qy, 2), muNew);
                if (trace.logNumerator == -std::numeric_limits<double>::infinity()) {
                    log("PB_KT_SUPPORT_VETO");
                    continue;
                }
                    double logRatio = trace.logNumerator - trace.logDenominator;
                if (c.angular.singular())
                    trace.logBound += c.angular.logWeight(phi);
                if (!std::isfinite(logRatio) || !std::isfinite(trace.logBound) ||
                    logRatio > trace.logBound + 1e-11) {
                    log("BOUND_FAILURE");
                    throw std::runtime_error("PB certified cell bound violated");
                }
                const double p = 6 * (z / (1 - z) + (1 - z) / z + z * (1 - z)),
                             phat = 6 * (1 / (1 - z) + 1 / z);
                const double w = p / phat * alpha_(mu2) / almax * std::exp(logRatio - trace.logBound);
                trace.acceptWeight = w;
                maxAcceptWeight = std::max(maxAcceptWeight, w);
                if (!(w >= 0 && w <= 1 + 1e-11 && std::isfinite(w))) {
                    log("ACCEPTANCE_FAILURE");
                    throw std::runtime_error("PB cell acceptance outside [0,1]");
                }
                expected += w;
                if (uniform(rng_) >= w) {
                    log("THINNING_VETO");
                    continue;
                }
                ++weighted;
                if (!accept(proposed)) {
                    log("PHYSICAL_EVENT_VETO");
                    ++r.vetoes;
                    ++kinematicVetoes;
                    r.rejections.push_back(proposed.emissions.back());
                    continue;
                }
                log("ACCEPT");
                r = proposed;
                mu = muNew;
                kx += qx;
                ky += qy;
                accepted = true;
            }
        }
        if (cfg_.firstOnly)
            return r;
    }
    throw std::runtime_error("PB branching budget exhausted");
}
} // namespace tmdshower
