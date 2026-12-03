#pragma once

// Read and write native event records and four-momenta.
#include "Pythia8/Pythia.h"
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
namespace cgc8 {
using Row = std::map<std::string, std::string>;
inline std::vector<Row> readTable(const std::string &path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Missing physical-event table");
    auto split = [](std::string s) {
        std::vector<std::string> v;
        std::istringstream a(s);
        std::string b;
        while (std::getline(a, b, '\t'))
            v.push_back(b);
        return v;
    };
    std::string line;
    std::getline(in, line);
    auto keys = split(line);
    std::vector<Row> out;
    while (std::getline(in, line)) {
        if (line.empty())
            continue;
        auto values = split(line);
        if (values.size() != keys.size())
            throw std::runtime_error("Physical-event table columns");
        Row r;
        for (size_t i = 0; i < keys.size(); ++i)
            r[keys[i]] = values[i];
        out.push_back(r);
    }
    return out;
}
inline Pythia8::Vec4 momentum(const Row &r) {
    return {std::stod(r.at("px")), std::stod(r.at("py")), std::stod(r.at("pz")),
            std::stod(r.at("E"))};
}
inline std::string precise(double value) {
    std::ostringstream out;
    out << std::setprecision(17) << value;
    return out.str();
}
inline void setMomentum(Row &r, const Pythia8::Vec4 &p) {
    r["E"] = precise(p.e());
    r["px"] = precise(p.px());
    r["py"] = precise(p.py());
    r["pz"] = precise(p.pz());
}
inline void writeActive(const std::string &path, const std::vector<Row> &rows) {
    std::vector<std::string> keys = {"index",
                                     "name",
                                     "pdg",
                                     "col",
                                     "acol",
                                     "E",
                                     "px",
                                     "py",
                                     "pz",
                                     "m",
                                     "origin",
                                     "owner",
                                     "native_floor",
                                     "LC_ordering_cap",
                                     "production_qT",
                                     "native_origin_upper"};
    std::ofstream out(path);
    for (size_t i = 0; i < keys.size(); ++i)
        out << (i ? "\t" : "") << keys[i];
    out << '\n';
    for (auto &r : rows) {
        for (size_t i = 0; i < keys.size(); ++i)
            out << (i ? "\t" : "") << r.at(keys[i]);
        out << '\n';
    }
}
} // namespace cgc8
