// Evaluate the pA dipole TMD ratio and its veto bound without a TMD grid.
#pragma once

#include "incoming_types.hpp"
#include "pb_target_density.hpp"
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
