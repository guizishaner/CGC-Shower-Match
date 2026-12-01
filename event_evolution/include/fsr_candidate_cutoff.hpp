// Map the physical FSR stop to the native candidate cutoff setting.
#pragma once

#include "Pythia8/Settings.h"
#include <algorithm>

namespace cgc8 {

// The physical stop is passed separately to TimeShower::pTnext.
inline double fsrCandidateCutoff(Pythia8::Settings &settings, double stop) {
    const auto entries = settings.getParmMap("timeshower:ptmin");
    const auto &cutoff = entries.at("timeshower:ptmin");
    return cutoff.hasMax ? std::min(stop, cutoff.valMax) : stop;
}

} // namespace cgc8
