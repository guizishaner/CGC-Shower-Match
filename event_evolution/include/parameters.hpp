#pragma once

// Load the native configuration and expose the run parameters shared by all drivers.
// Read the exact native projection of the single validated shared configuration.
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
class RuntimeParameters {
    std::map<std::string, std::string> values;
    bool loaded = false;
    std::string source;

  public:
    std::vector<std::string> pythiaSettings;
    void load(const std::string &path) {
        if (loaded) {
            if (source == path)
                return;
            throw std::runtime_error("Conflicting native parameter files");
        }
        std::ifstream in(path);
        if (!in)
            throw std::runtime_error("Missing native parameters");
        const std::set<std::string> required = {"sqrt_s",
                                                "pdf_set",
                                                "pdf_member",
                                                "Q_stop_I",
                                                "Q_stop_F",
                                                "gbw_Q0_sq_GeV2",
                                                "gbw_fit_x0",
                                                "gbw_lambda",
                                                "pb_beta0",
                                                "pb_kT_min_GeV",
                                                "primordial_sigma",
                                                "isr_trial_limit",
                                                "pb_trial_limit",
                                                "pb_branch_limit",
                                                "pb_cell_limit",
                                                "pb_z_max",
                                                "shower_charm_mass_GeV",
                                                "shower_bottom_mass_GeV",
                                                "primordial_attempt_limit",
                                                "eta_min",
                                                "eta_max",
                                                "trigger_pt_min",
                                                "trigger_pt_max",
                                                "associate_pt_min",
                                                "associate_pt_max",
                                                "alpha_mz",
                                                "alpha_order",
                                                "alpha_nfmax",
                                                "alpha_cmw",
                                                "alpha_max"};
        RuntimeParameters next;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty())
                continue;
            auto split = line.find('\t');
            if (split == std::string::npos)
                throw std::runtime_error("Malformed native parameter");
            auto name = line.substr(0, split), value = line.substr(split + 1);
            if (name == "pythia_setting") {
                next.pythiaSettings.push_back(value);
                continue;
            }
            if (!required.count(name) ||
                !next.values.emplace(name, value).second)
                throw std::runtime_error("Unknown/duplicate native parameter: " + name);
        }
        for (const auto &name : required)
            if (!next.values.count(name))
                throw std::runtime_error("Missing native parameter: " + name);
        next.source = path;
        next.loaded = true;
        for (const auto &entry : next.values)
            if (entry.first != "pdf_set")
                next.number(entry.first);
        if (next.number("pb_beta0") != .75 || next.number("pb_kT_min_GeV") <= 0.)
            throw std::runtime_error("Native events require the direct dipole PB prescription");
        *this = std::move(next);
    }
    bool initialized() const {
        return loaded;
    }
    const std::string &text(const std::string &name) const {
        return values.at(name);
    }
    double number(const std::string &name) const {
        if (!loaded)
            throw std::runtime_error("Native parameters are not initialized");
        size_t consumed = 0;
        const auto &text = values.at(name);
        double v = std::stod(text, &consumed);
        if (consumed != text.size() || !std::isfinite(v))
            throw std::runtime_error("Invalid native parameter: " + name);
        return v;
    }
    int integer(const std::string &name) const {
        double v = number(name);
        if (v != std::floor(v) || std::abs(v) > 2147483647)
            throw std::runtime_error("Invalid native integer");
        return int(v);
    }
    double numberOr(const std::string &name, double fallback) const {
        if (!loaded)
            throw std::runtime_error("Native parameters are not initialized");
        return values.count(name) ? number(name) : fallback;
    }
};
inline RuntimeParameters &parameters() {
    static RuntimeParameters value;
    if (!value.initialized()) {
        const char *path = std::getenv("GBW_NATIVE_PARAMETERS");
        if (path)
            value.load(path);
    }
    return value;
}
inline double cgcEnergy() {
    return parameters().number("sqrt_s");
}

inline std::string cgcSetting(double value) {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}
