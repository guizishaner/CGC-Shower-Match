// Bound the target transverse momentum over a PB proposal rectangle.
#pragma once
#include "incoming_types.hpp"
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
