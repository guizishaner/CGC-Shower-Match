// Represent the azimuthal proposal and its inverse cumulative distribution for PB trials.
#pragma once

#include "incoming_types.hpp"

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
