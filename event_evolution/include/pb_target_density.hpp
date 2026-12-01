// Provide equivalent number-density weights for the PB dz/z sampler.
#pragma once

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
