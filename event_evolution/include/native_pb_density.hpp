// Construct the direct momentum-space dipole input for the PB shower.
#pragma once

#include "dipole_pb_density.hpp"
#include "shared_coupling.hpp"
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
