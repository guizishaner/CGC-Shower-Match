#pragma once

// Provide equivalent number-density weights for the PB dz/z sampler.
#include <utility>

namespace incoming {
class PBTargetDensity {
  public:
    virtual ~PBTargetDensity() = default;
    virtual double coupling(double scale2) const = 0;
    virtual std::pair<double, double> numberLogs(double x, double k2, double parentX,
                                                 double parentK2, double mu) const = 0;
    virtual double ratioBound(double x, double k, double zLo, double zHi,
                              std::pair<double, double> parentK, double muLo,
                              double muHi) const = 0;
};
} // namespace incoming

// Bound the target transverse momentum over a PB proposal rectangle.
#include "event.hpp"
#include <algorithm>
#include <utility>

namespace incoming {
inline std::pair<double, double> daughterMomentumRange(double k, double qLo, double qHi,
                                                double phiLo, double phiHi) {
    if (!(k >= 0 && qLo >= 0 && qHi >= qLo && phiHi >= phiLo))
        throw std::domain_error("Invalid PB recoil interval");
    auto includes = [&](double angle) {
        return angle + 2 * pi * std::ceil((phiLo - angle) / (2 * pi)) <= phiHi;
    };
    const double cLo = includes(pi) ? -1. : std::min(std::cos(phiLo), std::cos(phiHi));
    const double cHi = includes(0.) ? 1. : std::max(std::cos(phiLo), std::cos(phiHi));
    // (k-q)^2 + 2*k*q*(1+cos(phi)) is stable near cancellation.
    auto norm2 = [&](double q, double c) {
        return (k - q) * (k - q) + 2 * k * q * (1. + c);
    };
    const double lower = norm2(std::clamp(-k * cLo, qLo, qHi), cLo);
    const double upper = std::max(norm2(qLo, cHi), norm2(qHi, cHi));
    const double guard = 2048 * std::numeric_limits<double>::epsilon() * (1 + k*k + qHi*qHi);
    return {std::sqrt(std::max(0., lower - guard)), std::sqrt(upper + guard)};
}
} // namespace incoming

// Evaluate the pA dipole TMD ratio and its veto bound without a TMD grid.
#include "event.hpp"

#include <algorithm>

namespace incoming {
using Interval = std::pair<double, double>;

// A numerical dipole can supply its momentum-space transform directly.
// Bounds enclose every x and k in the supplied intervals.
class FundamentalDipole {
  public:
    virtual ~FundamentalDipole() = default;
    virtual double saturationScale2(double x) const = 0;
    virtual Interval saturationBounds(Interval x) const = 0;
    virtual double logTransverseFactor(double x, double k2) const = 0;
    virtual double logTransverseUpper(Interval x, Interval k) const = 0;
};

class MGBWDipole final : public FundamentalDipole {
  public:
    MGBWDipole(double b0, double x0, double lambda)
        : b0_(b0), x0_(x0), lambda_(lambda) {
        if (!(b0 > 0 && x0 > 0 && lambda >= 0))
            throw std::domain_error("Invalid MGBW PB width");
    }

    double saturationScale2(double x) const override {
        if (!(0 < x && x <= 1.))
            throw std::domain_error("Dipole PB x outside (0,1]");
        return b0_ * std::pow(x0_ / x, lambda_);
    }

    Interval saturationBounds(Interval x) const override {
        return {saturationScale2(x.second), saturationScale2(x.first)};
    }

    double logTransverseFactor(double x, double k2) const override {
        return logShape(k2 / saturationScale2(x));
    }

    double logTransverseUpper(Interval x, Interval k) const override {
        const auto [bMin, bMax] = saturationBounds(x);
        const double uMin = k.first * k.first / bMax;
        const double uMax = k.second * k.second / bMin;
        // f(u) is maximal at u=1 and monotone on either side.
        return logShape(std::clamp(1., uMin, uMax));
    }

  private:
    static double logShape(double u) {
        // k^2 times the Fourier transform of S_F.
        return std::log(u) - 2 * std::log1p(u) - std::log(pi);
    }

    double b0_, x0_, lambda_;
};

class DipolePBDensity final : public PBTargetDensity {
  public:
    DipolePBDensity(const FundamentalDipole &dipole, std::function<double(double)> alpha,
                    std::function<double(double, double)> alphaUpper,
                    std::vector<double> knots, double beta0, double kMin)
        : dipole_(dipole), alpha_(std::move(alpha)), alphaUpper_(std::move(alphaUpper)),
          knots_(std::move(knots)), singleLog_(2 * beta0), kMin_(kMin) {
        if (!(beta0 >= 0 && kMin > 0))
            throw std::domain_error("Invalid dipole PB scales");
        std::sort(knots_.begin(), knots_.end());
    }

    double coupling(double scale2) const override {
        return alpha_(scale2);
    }

    double sudakovDifference(double b, double parentB, double t) const {
        const double childStart = std::min(t, b), parentStart = std::min(t, parentB);
        const double lower = std::min(childStart, parentStart);
        const double upper = std::max(childStart, parentStart);
        if (lower == upper)
            return 0;
        const double logT = std::log(t);
        const auto integrand = [&](double logScale2) {
            return coupling(std::exp(logScale2)) * (singleLog_ - (logT - logScale2));
        };
        double sum = 0, left = lower;
        for (double knot : knots_) {
            if (left < knot && knot < upper) {
                sum += integrate(integrand, std::log(left), std::log(knot));
                left = knot;
            }
        }
        sum += integrate(integrand, std::log(left), std::log(upper));
        return normalization_ * (parentStart < childStart ? sum : -sum);
    }

    std::pair<double, double> numberLogs(double x, double k2, double parentX,
                                         double parentK2, double mu) const override {
        if (parentK2 < kMin_ * kMin_)
            return {-std::numeric_limits<double>::infinity(), 0};
        if (!(k2 >= kMin_ * kMin_ && std::isfinite(k2) && std::isfinite(parentK2)))
            throw std::domain_error("Invalid current dipole PB momentum");
        const double child = dipole_.logTransverseFactor(x, k2);
        const double parent = dipole_.logTransverseFactor(parentX, parentK2);
        if (!std::isfinite(child) ||
            !(std::isfinite(parent) || parent == -std::numeric_limits<double>::infinity()))
            throw std::domain_error("Invalid dipole PB transform");
        const double exponent = sudakovDifference(dipole_.saturationScale2(x),
                                                    dipole_.saturationScale2(parentX), mu * mu);
        // Rescale both numbers by the common prefactor and child Sudakov.
        // G=F/x, so this pair belongs with the sampler's dz/z measure.
        return {parent - std::log(parentX) + exponent, child - std::log(x)};
    }

    double ratioBound(double x, double k, double zLo, double zHi, Interval parentK,
                      double muLo, double muHi) const override {
        if (k < kMin_ || parentK.second < kMin_)
            return -std::numeric_limits<double>::infinity();
        if (!(x <= zLo && zLo <= zHi && zHi <= 1 && 0 < muLo && muLo <= muHi))
            throw std::domain_error("Invalid dipole PB envelope interval");
        const Interval parentX{x / zHi, x / zLo};
        parentK.first = std::max(parentK.first, kMin_);
        const double shape = dipole_.logTransverseUpper(parentX, parentK);
        if (shape == -std::numeric_limits<double>::infinity())
            return shape;
        const double child = dipole_.logTransverseFactor(x, k * k);
        const double b = dipole_.saturationScale2(x);
        const auto parentB = dipole_.saturationBounds(parentX);
        const double exponent = sudakovUpper(b, parentB, muLo * muLo, muHi * muHi);
        const double bound = std::log(zHi) + shape - child + exponent;
        if (!std::isfinite(bound))
            throw std::runtime_error("Nonfinite dipole PB envelope");
        return bound + 3e-10 + 2048 * std::numeric_limits<double>::epsilon() *
                                   (1. + std::abs(shape) + std::abs(child) + std::abs(exponent));
    }

  private:
    double sudakovUpper(double b, Interval parentB, double tLo, double tHi) const {
        const auto [bMin, bMax] = parentB;
        const double aMin = std::min(b, bMin), aMax = std::max(b, bMax);
        if (tHi <= aMin || aMax == aMin)
            return 0.;
        const double alphaMax = alphaUpper_(aMin, std::min(aMax, tHi));
        const double bRef = std::clamp(b, bMin, bMax);
        const double reference = sudakovDifference(b, bRef, tLo);
        const auto logWidth = [](double lo, double hi) {
            return std::max(0., std::log(hi / lo));
        };
        // For parent b below child b, increasing t decreases the old
        // integrand and can add a positive slice just below the new t.
        double timeUpper = singleLog_ * logWidth(std::max(bRef, tLo), std::min(b, tHi));
        if (bRef > b) {
            // The interval is reversed. Bound the old and newly opened slices.
            timeUpper = logWidth(tLo, tHi) * logWidth(b, std::min(bRef, tLo)) +
                        std::max(0., std::log(tHi / std::max(b, tLo)) - singleLog_) *
                            logWidth(std::max(b, tLo), std::min(bRef, tHi));
        }
        const double extraLow =
            std::clamp(singleLog_ - std::log(tLo / std::min(bRef, tHi)), 0., singleLog_) *
            logWidth(bMin, std::min(bRef, tHi));
        const double extraHigh = std::max(0., std::log(tHi / bRef) - singleLog_) *
                                 logWidth(bRef, std::min(bMax, tHi));
        return reference + normalization_ * alphaMax * (timeUpper + std::max(extraLow, extraHigh));
    }

    static constexpr double normalization_ = 3. / (2. * pi);
    const FundamentalDipole &dipole_;
    std::function<double(double)> alpha_;
    std::function<double(double, double)> alphaUpper_;
    std::vector<double> knots_;
    double singleLog_, kMin_;
};
} // namespace incoming

// Construct the direct momentum-space dipole input for the PB shower.

#include "coupling.hpp"
#include <memory>

namespace incoming {
inline double nativeCouplingUpper(double lo, double hi, const std::vector<double> &knots) {
    if (!(0. < lo && lo <= hi))
        throw std::domain_error("Invalid coupling interval");
    double upper = sharedCoupling()(lo);
    // AlphaStrong at order 1 or 2 is decreasing within each flavour segment
    // and flat below the IR guard. Include the right limit at each threshold.
    for (double knot : knots) {
        if (lo <= knot && knot < hi) {
            const double right = std::nextafter(knot, hi);
            upper = std::max(upper, sharedCoupling()(right));
        }
    }
    return upper * (1. + 1e-12);
}

class NativePBInputs {
  public:
    NativePBInputs() {
        const auto alpha = [](double scale2) { return sharedCoupling()(scale2); };
        if (parameters().integer("alpha_order") > 2)
            throw std::domain_error("The dipole PB coupling bound supports native orders 1 and 2");
        auto knots = sharedCoupling().knots();
        dipole_ = std::make_unique<MGBWDipole>(parameters().number("gbw_Q0_sq_GeV2"),
                                             parameters().number("gbw_fit_x0"),
                                             parameters().number("gbw_lambda"));
        density_ = std::make_unique<DipolePBDensity>(
            *dipole_, alpha, [knots](double lo, double hi) {
                return nativeCouplingUpper(lo, hi, knots);
            }, knots, parameters().number("pb_beta0"), parameters().number("pb_kT_min_GeV"));
    }

    const PBTargetDensity &density() const { return *density_; }
    std::size_t proposalCellBudget() const {
        const auto configured = parameters().integer("pb_cell_limit");
        return std::min(configured, 512);
    }

  private:
    std::unique_ptr<FundamentalDipole> dipole_;
    std::unique_ptr<PBTargetDensity> density_;
};
} // namespace incoming

// Construct certified PB proposal cells from the direct dipole density.


#include "pb_shower.hpp"
#include <algorithm>
#include <queue>
namespace incoming {
inline std::vector<tmdshower::EnvelopeCell>
targetEnvelope(const PBTargetDensity &density, double x, double kx, double ky, double lo, double hi, double q0,
           double zCap, double rootS, double qTCap = std::numeric_limits<double>::infinity(),
           double proposalLo = 0., double proposalHi = 1.,
           std::function<bool(double, double, double, double, double, double)> possible = {},
           std::function<bool(double, double, double)> centre = {}, std::size_t cellBudget = 0,
           bool scoreTime = true) {
    using Cell = tmdshower::EnvelopeCell;
    struct Node {
        Cell cell;
        double rate, variation;
        bool operator<(const Node &b) const {
            return rate < b.rate;
        }
    };
    const double k = std::sqrt(kx * kx + ky * ky), angle = std::atan2(ky, kx);
    const std::size_t limit = cellBudget ? cellBudget : parameters().integer("pb_cell_limit");
    auto bound = [&](Cell c) {
        c.angular = {};
        if (possible && !possible(lo, hi, c.zlo, c.zhi, c.philo, c.phihi))
            return Node{c, -std::numeric_limits<double>::infinity(), 0};
        double qlo = std::max(q0, (1 - c.zhi) * lo), qhi = (1 - c.zlo) * hi;
        if (possible) {
            qhi = std::min(qhi, qTCap);
            double guard =
                2048 * std::numeric_limits<double>::epsilon() * (1 + std::abs(qlo) + std::abs(qhi));
            qlo =
                std::max(0., std::nextafter(qlo - guard, -std::numeric_limits<double>::infinity()));
            qhi = std::nextafter(qhi + guard, std::numeric_limits<double>::infinity());
        }
        if (qlo > qhi)
            return Node{c, -std::numeric_limits<double>::infinity(), 0};
        const auto recoil = daughterMomentumRange(k, qlo, qhi, c.philo - angle, c.phihi - angle);
        c.logBound = density.ratioBound(x, k, c.zlo, c.zhi, recoil, lo, hi);
        const double I = std::log((1 - c.zlo) / (1 - c.zhi)) +
                         std::log(c.zhi / c.zlo) + 1 / c.zlo - 1 / c.zhi;
        return Node{c, c.logBound + std::log(I * (c.phihi - c.philo) / (2 * pi)), 0};
    };
    // Only the refinement branches and nontrivial time panels need the centre score.
    auto scoreCell = [&](Node &node) {
        auto &c = node.cell;
        const double z = .5 * (c.zlo + c.zhi), phi = .5 * (c.philo + c.phihi),
                     mu = std::sqrt(lo * hi), qc = (1 - z) * mu;
        if (qc < q0 || qc > qTCap || (centre && !centre(mu, z, phi)))
            return;
        const auto densityLogs = density.numberLogs(x, k * k, x / z,
                                          std::pow(kx + qc * std::cos(phi), 2) +
                                              std::pow(ky + qc * std::sin(phi), 2),
                                          mu);
        const double actual = densityLogs.first - densityLogs.second;
        if (actual == -std::numeric_limits<double>::infinity())
            return;
        if (actual > c.logBound + 1e-9)
            throw std::runtime_error("PB target density bound failed centre check");
        // This refinement score does not enter the acceptance probability.
        double score = std::max(0., c.logBound - actual);
        // pb_resume leaves timeScore at zero, as before, so only
        // EnvelopeTimePanelRequired narrows its time panel.
        if (scoreTime)
            c.timeScore = score * (hi - lo) / std::max(hi, 1e-300);
        node.variation = score;
    };
    const double zmax = std::min({zCap, 1 - q0 / hi, x * rootS / lo, proposalHi});
    if (!(qTCap >= 0))
        throw std::runtime_error("Invalid proposal hardness cap");
    double zmin = std::max(x, proposalLo);
    if (std::isfinite(qTCap)) {
        const double ratio = qTCap / lo;
        const double outward = 256 * std::numeric_limits<double>::epsilon() * (1 + std::abs(ratio));
        zmin = std::max(
            zmin, std::nextafter(1 - ratio - outward, -std::numeric_limits<double>::infinity()));
    }
    if (zmax <= zmin)
        return {};
    auto boundaryCheck = [&](const std::vector<Cell> &cover) {
        // When the z support changes rapidly with time, future-only cells can
        // dominate a constant-rate envelope at the upper edge. Refine TIME
        // before spending the trial budget on hemisphere/resolution vetoes.
        // These clipped rates are efficiency diagnostics, never acceptance rates.
        if (cover.empty())
            return;
        const double ztop = std::min({zCap, 1 - q0 / hi, x * rootS / hi, proposalHi});
        double zbottom = std::max(x, proposalLo);
        if (std::isfinite(qTCap))
            zbottom = std::max(zbottom, 1 - qTCap / hi);
        std::vector<double> rates;
        rates.reserve(cover.size());
        double peak = -std::numeric_limits<double>::infinity();
        auto integral = [](double l, double h) {
            return std::log((1 - l) / (1 - h)) + std::log(h / l) + 1 / l - 1 / h;
        };
        for (auto &c : cover) {
            double v =
                c.logBound + std::log(integral(c.zlo, c.zhi) * c.angular.integral(c.philo, c.phihi) / (2 * pi));
            rates.push_back(v);
            peak = std::max(peak, v);
        }
        double all = 0, active = 0;
        for (std::size_t j = 0; j < cover.size(); ++j) {
            auto &c = cover[j];
            double w = std::exp(rates[j] - peak);
            all += w;
            double l = std::max(c.zlo, zbottom), h = std::min(c.zhi, ztop);
            if (h > l)
                active += w * integral(l, h) / integral(c.zlo, c.zhi);
        }
        double logIntensity = peak + std::log(all) +
                              std::log(6 * density.coupling(q0 * q0) / (2 * pi)) +
                              std::log(2 * std::log1p((hi - lo) / lo));
        if (logIntensity > std::log(64.) && active < .5 * all)
            throw tmdshower::EnvelopeTimePanelRequired(16.);
    };
    const double v0 = std::log(zmin / (1 - zmin)), v1 = std::log(zmax / (1 - zmax));
    std::priority_queue<Node> pending;
    constexpr int nz = 16, np = 8;
    for (int iz = 0; iz < nz; ++iz) {
        double zl = iz == 0 ? zmin : 1 / (1 + std::exp(-(v0 + (v1 - v0) * iz / nz))),
               zh = iz + 1 == nz ? zmax : 1 / (1 + std::exp(-(v0 + (v1 - v0) * (iz + 1) / nz)));
        for (int ip = 0; ip < np; ++ip) {
            auto n = bound(Cell{zl, zh, 2 * pi * ip / np, 2 * pi * (ip + 1) / np, 0});
            if (std::isfinite(n.rate))
                pending.push(n);
        }
    }
    // Every initial rectangle already has a certified density bound.
    // If its COMPLETE integrated proposal intensity is small, tighter relative
    // bounds waste work. Return the same covering rectangles without refinement.
    // The finite intensity is still sampled and exactly thinned: no probability
    // is dropped, and neither the clock nor the RNG is touched here.
    if (!pending.empty()) {
        auto copy = pending;
        const double peak = copy.top().rate;
        double sum = 0;
        std::vector<Cell> covering;
        covering.reserve(copy.size());
        while (!copy.empty()) {
            const auto n = copy.top();
            copy.pop();
            sum += std::exp(n.rate - peak);
            covering.push_back(n.cell);
        }
        const double dt = 2 * std::log1p((hi - lo) / lo);
        const double logIntensity = peak + std::log(sum) +
                                    std::log(6 * density.coupling(q0 * q0) / (2 * pi)) +
                                    std::log(dt);
        if (logIntensity < std::log(.01))
            return covering;
        boundaryCheck(covering);
    }
    // Detect irreducible time variation at any spatial-cell centre.
    auto timeDefect = [&](const Node &n) {
        const double z = .5 * (n.cell.zlo + n.cell.zhi), phi = .5 * (n.cell.philo + n.cell.phihi);
        const double qlo = std::max(q0, (1 - z) * lo),
                     qhi = possible ? std::min(qTCap, (1 - z) * hi) : (1 - z) * hi;
        if (qlo > qhi)
            return 0.;
        const double mu = std::min(hi, std::max(std::sqrt(lo * hi), q0 / (1 - z)));
        const double qt = (1 - z) * mu;
        if (qt > qTCap || (centre && !centre(mu, z, phi)))
            return 0.;
        const auto recoil = daughterMomentumRange(k, qlo, qhi, phi - angle, phi - angle);
        const double upper = density.ratioBound(x, k, z, z, recoil, lo, hi);
        const auto densityLogs = density.numberLogs(x, k * k, x / z,
                                                std::pow(kx + qt * std::cos(phi), 2) +
                                                    std::pow(ky + qt * std::sin(phi), 2),
                                                mu);
        const double actual = densityLogs.first - densityLogs.second;
        return actual == -std::numeric_limits<double>::infinity() ? 0. : std::max(0., upper - actual);
    };
    if (pending.empty())
        return {};
    auto initial = pending;
    const double highest = initial.top().rate;
    while (!initial.empty()) {
        const auto n = initial.top();
        initial.pop();
        if (n.rate >= highest - 24.) {
            const double defect = timeDefect(n);
            if (defect > 2.)
                throw tmdshower::EnvelopeTimePanelRequired(defect);
        }
    }
    std::vector<Cell> result;
    double best = -std::numeric_limits<double>::infinity();
    while (!pending.empty()) {
        Node n = pending.top();
        pending.pop();
        // The largest remaining/retained cell rate times the cell count bounds
        // the COMPLETE covering intensity. Stop relative refinement if this
        // certified intensity is already small; every cell is still sampled.
        const double logCoverUpper = std::max(best, n.rate) +
                                     std::log(double(result.size() + pending.size() + 1)) +
                                     std::log(6 * density.coupling(q0 * q0) / (2 * pi)) +
                                     std::log(2 * std::log1p((hi - lo) / lo));
        if (logCoverUpper < std::log(.01)) {
            result.push_back(n.cell);
            while (!pending.empty()) {
                result.push_back(pending.top().cell);
                pending.pop();
            }
            return result;
        }
        scoreCell(n);
        if (n.variation < 3 || n.rate < best - 24) {
            result.push_back(n.cell);
            best = std::max(best, n.rate);
            continue;
        }
        if (result.size() + pending.size() + std::size_t(1) > limit) {
            // Every remaining cell still covers its full interval with a
            // certified bound. Refinement only changes proposal efficiency.
            result.push_back(n.cell);
            while (!pending.empty()) {
                result.push_back(pending.top().cell);
                pending.pop();
            }
            break;
        }
        const double defect = timeDefect(n);
        if (defect > 2.)
            throw tmdshower::EnvelopeTimePanelRequired(defect);
        // Choose the split with the smaller certified integrated proposal rate.
        // Both alternatives exactly partition the same complete rectangle.
        Cell zl = n.cell, zr = n.cell, pl = n.cell, pr = n.cell;
        const double zm = 1 / (1 + std::exp(-.5 * (std::log(zl.zlo / (1 - zl.zlo)) +
                                                   std::log(zl.zhi / (1 - zl.zhi)))));
        const double pm = .5 * (pl.philo + pl.phihi);
        const bool canZ = zm > zl.zlo && zm<zl.zhi, canP = pm> pl.philo && pm < pl.phihi;
        if (!canZ && !canP)
            throw std::runtime_error("PB proposal cell cannot subdivide");
        auto addRate = [](double a, double b) {
            if (!std::isfinite(a))
                return b;
            if (!std::isfinite(b))
                return a;
            double m = std::max(a, b);
            return m + std::log1p(std::exp(std::min(a, b) - m));
        };
        if (canZ && canP) {
            zl.zhi = zm;
            zr.zlo = zm;
            pl.phihi = pm;
            pr.philo = pm;
            const auto zleft = bound(zl), zright = bound(zr), pleft = bound(pl), pright = bound(pr);
            if (addRate(zleft.rate, zright.rate) <= addRate(pleft.rate, pright.rate)) {
                if (std::isfinite(zleft.rate))
                    pending.push(zleft);
                if (std::isfinite(zright.rate))
                    pending.push(zright);
            } else {
                if (std::isfinite(pleft.rate))
                    pending.push(pleft);
                if (std::isfinite(pright.rate))
                    pending.push(pright);
            }
        } else if (canZ) {
            zl.zhi = zm;
            zr.zlo = zm;
            for (auto c : {zl, zr}) {
                auto n = bound(c);
                if (std::isfinite(n.rate))
                    pending.push(n);
            }
        } else {
            pl.phihi = pm;
            pr.philo = pm;
            for (auto c : {pl, pr}) {
                auto n = bound(c);
                if (std::isfinite(n.rate))
                    pending.push(n);
            }
        }
    }
    boundaryCheck(result);
    return result;
}
} // namespace incoming
