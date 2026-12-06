#pragma once

// Recover the complete rejected-trial stopping time, not a new random draw.
#include "pb_shower.hpp"
inline tmdshower::SavedPBPrefix
resumeTrace(const std::string &path, unsigned seed, double x, double initialX, double initialY,
            const std::function<bool(const incoming::Chain &)> &physical, const std::string &out) {
    using namespace incoming;
    tmdshower::SavedPBPrefix saved;
    saved.chain.seedX = saved.chain.xEnd = x;
    saved.chain.idEnd = 21;
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("Missing exact PB stopping-time trace");
    std::string line;
    std::getline(f, line);
    auto split = [](const std::string &s) {
        std::vector<std::string> v;
        std::istringstream q(s);
        std::string t;
        while (std::getline(q, t, '\t'))
            v.push_back(t);
        return v;
    };
    auto fields = split(line);
    double previousClock = NAN;
    std::string previousReason;
    bool seen = false;
    std::uint64_t calls = 0;
    std::string last;
    while (std::getline(f, line)) {
        auto values = split(line);
        if (values.size() != fields.size())
            throw std::runtime_error("Incomplete PB trace row");
        cgc8::Row t;
        for (std::size_t i = 0; i < fields.size(); ++i)
            t[fields[i]] = values[i];
        const auto reason = t.at("decision");
        if (reason == "TOTAL_TRIAL_BUDGET_FAILURE")
            break;
        double top = std::stod(t.at("clock_top")), clock = std::stod(t.at("clock"));
        if (!seen || previousReason == "TIME_PANEL_BOUNDARY" || top != previousClock)
            saved.anchor = top;
        seen = true;
        previousClock = clock;
        previousReason = reason;
        last = reason;
        if (reason == "TIME_PANEL_BOUNDARY")
            calls += 1;
        else if (reason == "RESOLUTION_VETO")
            calls += 4;
        else if (reason == "HEMISPHERE_VETO" || reason == "NECESSARY_SUPPORT_VETO"
                 || reason == "PB_KT_SUPPORT_VETO" || reason == "WW_KT_SUPPORT_VETO")
            calls += 5;
        else if (reason == "THINNING_VETO" || reason == "PHYSICAL_EVENT_VETO" || reason == "ACCEPT")
            calls += 6;
        else
            throw std::runtime_error("Unknown PB stopping-time RNG path");
        saved.chain.trials = std::stoi(t.at("trial"));
        saved.logOffset = std::stod(t.at("latent_log_offset"));
        if (reason != "TIME_PANEL_BOUNDARY") {
            saved.mu = std::stod(t.at("scale"));
            saved.kx = std::stod(t.at("k_before_x"));
            saved.ky = std::stod(t.at("k_before_y"));
        }
        if (reason == "ACCEPT" || reason == "PHYSICAL_EVENT_VETO") {
            Emission e;
            e.parent = e.daughter = e.emitted = 21;
            e.side = -1;
            e.mass = 0;
            e.trial = saved.chain.trials;
            e.branch = std::stoi(t.at("branch"));
            e.z = std::stod(t.at("z"));
            e.scale = std::stod(t.at("scale"));
            e.xBefore = std::stod(t.at("x_before"));
            e.xAfter = std::stod(t.at("x_after"));
            e.p = Pythia8::Vec4(std::stod(t.at("px")), std::stod(t.at("py")), std::stod(t.at("pz")),
                                std::stod(t.at("E")));
            if (reason == "PHYSICAL_EVENT_VETO") {
                ++saved.chain.vetoes;
                saved.chain.rejections.push_back(e);
            } else {
                if (e.xBefore != saved.chain.xEnd)
                    throw std::runtime_error("PB accepted prefix x mismatch");
                saved.chain.emissions.push_back(e);
                saved.chain.xEnd = e.xAfter;
                saved.kx = std::stod(t.at("k_after_x"));
                saved.ky = std::stod(t.at("k_after_y"));
                if (!physical(saved.chain))
                    throw std::runtime_error(
                        "PB accepted prefix failed unchanged physical callback");
            }
        }
    }
    if (!seen || last == "TIME_PANEL_BOUNDARY")
        throw std::runtime_error("Stopping time needs deterministic boundary replay");
    if (LogEvolutionClock::restore(saved.anchor, saved.logOffset).value() != previousClock)
        throw std::runtime_error("PB stopping clock is not bit identical");
    saved.rngCalls = calls;
    std::mt19937_64 a(seed), b(seed);
    a.discard(calls);
    for (std::uint64_t i = 0; i < calls; ++i)
        b();
    if (a != b)
        throw std::runtime_error("PB RNG exact seek failed");
    if (saved.chain.emissions.empty() && (saved.kx != initialX || saved.ky != initialY))
        throw std::runtime_error("PB zero-prefix latent momentum mismatch");
    std::ofstream gate(out + "/RESUME_GATE.tsv");
    gate << std::setprecision(17)
         << "status\tPASS_EXACT_STOPPING_TIME_AND_RNG_SEEK\naccepted_prefix\t"
         << saved.chain.emissions.size() << "\ntrials_prefix\t" << saved.chain.trials
         << "\nrng_calls\t" << calls << "\nanchor\t" << saved.anchor << "\nlatent_log_offset\t"
         << saved.logOffset << "\nlast_reason\t" << last << "\n";
    return saved;
}
