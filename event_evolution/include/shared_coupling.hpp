// Share the native PYTHIA coupling and settings without modifying PYTHIA sources.
#pragma once
#include "Pythia8/Pythia.h"
#include "runtime_parameters.hpp"
#include <algorithm>
#include <mutex>

extern "C" double cgc_alpha_freeze_cap();

class SharedCoupling {
    Pythia8::AlphaStrong alpha;
    std::mutex lock;
    double freeze2 = 0;

  public:
    SharedCoupling(double value, int order, int nfmax, bool cmw, double maximum) {
        if (!(value > 0 && value < 1) || (order != 1 && order != 2 && order != 3) ||
            (nfmax != 5 && nfmax != 6) || cmw)
            throw std::runtime_error("Invalid common MSbar coupling parameters");
        if (maximum != cgc_alpha_freeze_cap())
            throw std::runtime_error("Configured coupling cap differs from the native shower cap");
        // Match the unmodified SimpleSpaceShower/SimpleTimeShower threshold defaults.
        alpha.setThresholds(1.5, 4.8, 171.0);
        alpha.init(value, order, nfmax, false, maximum, 0.);
        double lo = 1e-12, hi = 1.;
        while (alpha.alphaS(hi) >= maximum * (1. - 1e-14))
            hi *= 2.;
        for (int i = 0; i < 100; ++i) {
            double mid = std::sqrt(lo * hi);
            if (alpha.alphaS(mid) >= maximum * (1. - 1e-14))
                lo = mid;
            else
                hi = mid;
        }
        freeze2 = std::sqrt(lo * hi);
    }
    double operator()(double q2) {
        if (!(q2 > 0 && std::isfinite(q2)))
            throw std::runtime_error("Positive finite coupling scale required");
        std::lock_guard<std::mutex> guard(lock);
        double a = alpha.alphaS(q2);
        if (!(a > 0 && std::isfinite(a)))
            throw std::runtime_error("Native AlphaStrong returned invalid coupling");
        return std::min(a, cgc_alpha_freeze_cap());
    }
    double lambda3() {
        return alpha.Lambda3();
    }
    double threshold(int n) {
        return alpha.muThres2(n);
    }
    double freezeScale2() const { return freeze2; }
    std::vector<double> knots() {
        // Include all native flavour thresholds and both documented infrared guard margins.
        return {alpha.muThres2(4), alpha.muThres2(5), alpha.muThres2(6),
                std::pow(1.07 * alpha.Lambda3(), 2), std::pow(1.33 * alpha.Lambda3(), 2), freeze2};
    }
};
inline SharedCoupling &sharedCoupling() {
    static SharedCoupling a(parameters().number("alpha_mz"), parameters().integer("alpha_order"),
                            parameters().integer("alpha_nfmax"), parameters().integer("alpha_cmw"),
                            parameters().number("alpha_max"));
    return a;
}
inline void configureNativeCoupling(Pythia8::Pythia &p) {
    if (cgc_alpha_freeze_cap() != parameters().number("alpha_max"))
        throw std::runtime_error("Configured native shower coupling cap mismatch");
    auto set = [&](const std::string &s) {
        if (!p.readString(s))
            throw std::runtime_error("Rejected common coupling setting: " + s);
    };
    std::ostringstream a;
    a << std::setprecision(17) << parameters().number("alpha_mz");
    set("StandardModel:alphaSnfmax = " + std::to_string(parameters().integer("alpha_nfmax")));
    for (const std::string side : {"SpaceShower:", "TimeShower:"}) {
        set(side + "alphaSvalue = " + a.str());
        set(side + "alphaSorder = " + std::to_string(parameters().integer("alpha_order")));
        set(side + "alphaSuseCMW = off");
        set(side + "renormMultFac = 1.");
    }
    set("TimeShower:alphaSmax = 0.7");
    set("TimeShower:alphaSrenormShift = 0.");
}

// Reject conflicting generic settings instead of silently desynchronizing alpha_s.
inline void verifyNativeCoupling(Pythia8::Pythia &p) {
    for (const std::string side : {"SpaceShower:", "TimeShower:"}) {
        if (p.settings.parm(side + "alphaSvalue") != parameters().number("alpha_mz") ||
            p.settings.mode(side + "alphaSorder") != parameters().integer("alpha_order") ||
            p.settings.flag(side + "alphaSuseCMW") || p.settings.parm(side + "renormMultFac") != 1.)
            throw std::runtime_error("Native shower coupling conflicts with the common provider");
    }
    if (p.settings.mode("StandardModel:alphaSnfmax") != parameters().integer("alpha_nfmax") ||
        p.settings.parm("TimeShower:alphaSmax") != parameters().number("alpha_max") ||
        p.settings.parm("TimeShower:alphaSrenormShift") != 0.)
        throw std::runtime_error(
            "Native coupling threshold/infrared configuration conflicts with the common provider");
}
