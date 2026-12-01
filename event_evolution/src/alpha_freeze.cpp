// Apply the common infrared cap to the PYTHIA 8.318 full and shower-veto couplings.
#include "Pythia8/StandardModel.h"
#include <algorithm>
#include <cmath>
#include <dlfcn.h>
#include <stdexcept>

namespace {
constexpr double maximumCoupling = 0.7;

template <typename Function> Function nativeFunction(const char *symbol) {
    auto function = reinterpret_cast<Function>(dlsym(RTLD_NEXT, symbol));
    if (!function)
        throw std::runtime_error("Cannot resolve a PYTHIA 8.318 AlphaStrong method");
    return function;
}
}

extern "C" double cgc_alpha_freeze_cap() {
    return maximumCoupling;
}

void Pythia8::AlphaStrong::init(double value, int order, int nfmax, bool cmw,
                               double maximum, double shift) {
    using Initialize = void (*)(AlphaStrong *, double, int, int, bool, double, double);
    static const auto original = nativeFunction<Initialize>("_ZN7Pythia811AlphaStrong4initEdiibdd");
    if (maximum > 0 && maximum < maximumCoupling)
        throw std::runtime_error("A native coupling requested a conflicting infrared cap");
    original(this, value, order, nfmax, cmw, maximumCoupling, shift);
}

double Pythia8::AlphaStrong::alphaS(double scale2) {
    using Evaluate = double (*)(AlphaStrong *, double);
    static const auto original = nativeFunction<Evaluate>("_ZN7Pythia811AlphaStrong6alphaSEd");
    // The native repeated-scale fast path returns the cached value before applying valueMax.
    return std::min(original(this, scale2), maximumCoupling);
}

double Pythia8::AlphaStrong::alphaS2OrdCorr(double scale2) {
    using Correction = double (*)(AlphaStrong *, double);
    static const auto original = nativeFunction<Correction>("_ZN7Pythia811AlphaStrong14alphaS2OrdCorrEd");
    // The factored shower calls evaluate alphaS1Ord and then multiply by this correction.
    const double leading = alphaS1Ord(scale2);
    const double correction = original(this, scale2);
    if (!(leading > 0 && correction > 0 && std::isfinite(leading) && std::isfinite(correction)))
        throw std::runtime_error("Invalid native factored coupling");
    return std::min(correction, maximumCoupling / leading);
}
