// Construct certified PB proposal cells from the direct dipole density.
#pragma once
#include "pb_target_density.hpp"
#include "pb_momentum_bounds.hpp"
#include "tmd_shower.hpp"
#include <algorithm>
#include <queue>
namespace incoming {
inline std::vector<tmdshower::EnvelopeCell>
targetEnvelope(const PBTargetDensity &density, double x, double kx, double ky, double lo, double hi, double q0,
           double zCap, double rootS, double qTCap = std::numeric_limits<double>::infinity(),
           double proposalLo = 0., double proposalHi = 1.,
           std::function<bool(double, double, double, double, double, double)> possible = {},
           std::function<bool(double, double, double)> centre = {}, std::size_t cellBudget = 0) {
    using Cell = tmdshower::EnvelopeCell;
    struct Node {
        Cell cell;
        double rate, variation;
        bool operator<(const Node &b) const {
            return rate < b.rate;
        }
    };
    const double k = std::sqrt(kx * kx + ky * ky), angle = std::atan2(ky, kx);
    const std::size_t limit = cellBudget ? cellBudget : parameters().integer("pb_cell_limit");
    auto bound = [&](Cell c) {
        c.angular = {};
        if (possible && !possible(lo, hi, c.zlo, c.zhi, c.philo, c.phihi))
            return Node{c, -std::numeric_limits<double>::infinity(), 0};
        double qlo = std::max(q0, (1 - c.zhi) * lo), qhi = (1 - c.zlo) * hi;
        if (possible) {
            qhi = std::min(qhi, qTCap);
            double guard =
                2048 * std::numeric_limits<double>::epsilon() * (1 + std::abs(qlo) + std::abs(qhi));
            qlo =
                std::max(0., std::nextafter(qlo - guard, -std::numeric_limits<double>::infinity()));
            qhi = std::nextafter(qhi + guard, std::numeric_limits<double>::infinity());
        }
        if (qlo > qhi)
            return Node{c, -std::numeric_limits<double>::infinity(), 0};
        const auto recoil = daughterMomentumRange(k, qlo, qhi, c.philo - angle, c.phihi - angle);
        c.logBound = density.ratioBound(x, k, c.zlo, c.zhi, recoil, lo, hi);
        const double I = std::log((1 - c.zlo) / (1 - c.zhi)) +
                         std::log(c.zhi / c.zlo) + 1 / c.zlo - 1 / c.zhi;
        return Node{c, c.logBound + std::log(I * (c.phihi - c.philo) / (2 * pi)), 0};
    };
    // Only the refinement branches and nontrivial time panels need the centre score.
    auto scoreCell = [&](Node &node) {
        auto &c = node.cell;
        const double z = .5 * (c.zlo + c.zhi), phi = .5 * (c.philo + c.phihi),
                     mu = std::sqrt(lo * hi), qc = (1 - z) * mu;
        if (qc < q0 || qc > qTCap || (centre && !centre(mu, z, phi)))
            return;
        const auto densityLogs = density.numberLogs(x, k * k, x / z,
                                          std::pow(kx + qc * std::cos(phi), 2) +
                                              std::pow(ky + qc * std::sin(phi), 2),
                                          mu);
        const double actual = densityLogs.first - densityLogs.second;
        if (actual == -std::numeric_limits<double>::infinity())
            return;
        if (actual > c.logBound + 1e-9)
            throw std::runtime_error("PB target density bound failed centre check");
        // This refinement score does not enter the acceptance probability.
        double score = std::max(0., c.logBound - actual);
        c.timeScore = score * (hi - lo) / std::max(hi, 1e-300);
        node.variation = score;
    };
    const double zmax = std::min({zCap, 1 - q0 / hi, x * rootS / lo, proposalHi});
    if (!(qTCap >= 0))
        throw std::runtime_error("Invalid proposal hardness cap");
    double zmin = std::max(x, proposalLo);
    if (std::isfinite(qTCap)) {
        const double ratio = qTCap / lo;
        const double outward = 256 * std::numeric_limits<double>::epsilon() * (1 + std::abs(ratio));
        zmin = std::max(
            zmin, std::nextafter(1 - ratio - outward, -std::numeric_limits<double>::infinity()));
    }
    if (zmax <= zmin)
        return {};
    auto boundaryCheck = [&](const std::vector<Cell> &cover) {
        // When the z support changes rapidly with time, future-only cells can
        // dominate a constant-rate envelope at the upper edge. Refine TIME
        // before spending the trial budget on hemisphere/resolution vetoes.
        // These clipped rates are efficiency diagnostics, never acceptance rates.
        if (cover.empty())
            return;
        const double ztop = std::min({zCap, 1 - q0 / hi, x * rootS / hi, proposalHi});
        double zbottom = std::max(x, proposalLo);
        if (std::isfinite(qTCap))
            zbottom = std::max(zbottom, 1 - qTCap / hi);
        std::vector<double> rates;
        rates.reserve(cover.size());
        double peak = -std::numeric_limits<double>::infinity();
        auto integral = [](double l, double h) {
            return std::log((1 - l) / (1 - h)) + std::log(h / l) + 1 / l - 1 / h;
        };
        for (auto &c : cover) {
            double v =
                c.logBound + std::log(integral(c.zlo, c.zhi) * c.angular.integral(c.philo, c.phihi) / (2 * pi));
            rates.push_back(v);
            peak = std::max(peak, v);
        }
        double all = 0, active = 0;
        for (std::size_t j = 0; j < cover.size(); ++j) {
            auto &c = cover[j];
            double w = std::exp(rates[j] - peak);
            all += w;
            double l = std::max(c.zlo, zbottom), h = std::min(c.zhi, ztop);
            if (h > l)
                active += w * integral(l, h) / integral(c.zlo, c.zhi);
        }
        double logIntensity = peak + std::log(all) +
                              std::log(6 * density.coupling(q0 * q0) / (2 * pi)) +
                              std::log(2 * std::log1p((hi - lo) / lo));
        if (logIntensity > std::log(64.) && active < .5 * all)
            throw tmdshower::EnvelopeTimePanelRequired(16.);
    };
    const double v0 = std::log(zmin / (1 - zmin)), v1 = std::log(zmax / (1 - zmax));
    std::priority_queue<Node> pending;
    constexpr int nz = 16, np = 8;
    for (int iz = 0; iz < nz; ++iz) {
        double zl = iz == 0 ? zmin : 1 / (1 + std::exp(-(v0 + (v1 - v0) * iz / nz))),
               zh = iz + 1 == nz ? zmax : 1 / (1 + std::exp(-(v0 + (v1 - v0) * (iz + 1) / nz)));
        for (int ip = 0; ip < np; ++ip) {
            auto n = bound(Cell{zl, zh, 2 * pi * ip / np, 2 * pi * (ip + 1) / np, 0});
            if (std::isfinite(n.rate))
                pending.push(n);
        }
    }
    // Every initial rectangle already has a certified density bound.
    // If its COMPLETE integrated proposal intensity is small, tighter relative
    // bounds waste work. Return the same covering rectangles without refinement.
    // The finite intensity is still sampled and exactly thinned: no probability
    // is dropped, and neither the clock nor the RNG is touched here.
    if (!pending.empty()) {
        auto copy = pending;
        const double peak = copy.top().rate;
        double sum = 0;
        std::vector<Cell> covering;
        covering.reserve(copy.size());
        while (!copy.empty()) {
            const auto n = copy.top();
            copy.pop();
            sum += std::exp(n.rate - peak);
            covering.push_back(n.cell);
        }
        const double dt = 2 * std::log1p((hi - lo) / lo);
        const double logIntensity = peak + std::log(sum) +
                                    std::log(6 * density.coupling(q0 * q0) / (2 * pi)) +
                                    std::log(dt);
        if (logIntensity < std::log(.01))
            return covering;
        boundaryCheck(covering);
    }
    // Detect irreducible time variation at any spatial-cell centre.
    auto timeDefect = [&](const Node &n) {
        const double z = .5 * (n.cell.zlo + n.cell.zhi), phi = .5 * (n.cell.philo + n.cell.phihi);
        const double qlo = std::max(q0, (1 - z) * lo),
                     qhi = possible ? std::min(qTCap, (1 - z) * hi) : (1 - z) * hi;
        if (qlo > qhi)
            return 0.;
        const double mu = std::min(hi, std::max(std::sqrt(lo * hi), q0 / (1 - z)));
        const double qt = (1 - z) * mu;
        if (qt > qTCap || (centre && !centre(mu, z, phi)))
            return 0.;
        const auto recoil = daughterMomentumRange(k, qlo, qhi, phi - angle, phi - angle);
        const double upper = density.ratioBound(x, k, z, z, recoil, lo, hi);
        const auto densityLogs = density.numberLogs(x, k * k, x / z,
                                                std::pow(kx + qt * std::cos(phi), 2) +
                                                    std::pow(ky + qt * std::sin(phi), 2),
                                                mu);
        const double actual = densityLogs.first - densityLogs.second;
        return actual == -std::numeric_limits<double>::infinity() ? 0. : std::max(0., upper - actual);
    };
    if (pending.empty())
        return {};
    auto initial = pending;
    const double highest = initial.top().rate;
    while (!initial.empty()) {
        const auto n = initial.top();
        initial.pop();
        if (n.rate >= highest - 24.) {
            const double defect = timeDefect(n);
            if (defect > 2.)
                throw tmdshower::EnvelopeTimePanelRequired(defect);
        }
    }
    std::vector<Cell> result;
    double best = -std::numeric_limits<double>::infinity();
    while (!pending.empty()) {
        Node n = pending.top();
        pending.pop();
        // The largest remaining/retained cell rate times the cell count bounds
        // the COMPLETE covering intensity. Stop relative refinement if this
        // certified intensity is already small; every cell is still sampled.
        const double logCoverUpper = std::max(best, n.rate) +
                                     std::log(double(result.size() + pending.size() + 1)) +
                                     std::log(6 * density.coupling(q0 * q0) / (2 * pi)) +
                                     std::log(2 * std::log1p((hi - lo) / lo));
        if (logCoverUpper < std::log(.01)) {
            result.push_back(n.cell);
            while (!pending.empty()) {
                result.push_back(pending.top().cell);
                pending.pop();
            }
            return result;
        }
        scoreCell(n);
        if (n.variation < 3 || n.rate < best - 24) {
            result.push_back(n.cell);
            best = std::max(best, n.rate);
            continue;
        }
        if (result.size() + pending.size() + std::size_t(1) > limit) {
            // Every remaining cell still covers its full interval with a
            // certified bound. Refinement only changes proposal efficiency.
            result.push_back(n.cell);
            while (!pending.empty()) {
                result.push_back(pending.top().cell);
                pending.pop();
            }
            break;
        }
        const double defect = timeDefect(n);
        if (defect > 2.)
            throw tmdshower::EnvelopeTimePanelRequired(defect);
        // Choose the split with the smaller certified integrated proposal rate.
        // Both alternatives exactly partition the same complete rectangle.
        Cell zl = n.cell, zr = n.cell, pl = n.cell, pr = n.cell;
        const double zm = 1 / (1 + std::exp(-.5 * (std::log(zl.zlo / (1 - zl.zlo)) +
                                                   std::log(zl.zhi / (1 - zl.zhi)))));
        const double pm = .5 * (pl.philo + pl.phihi);
        const bool canZ = zm > zl.zlo && zm<zl.zhi, canP = pm> pl.philo && pm < pl.phihi;
        if (!canZ && !canP)
            throw std::runtime_error("PB proposal cell cannot subdivide");
        auto addRate = [](double a, double b) {
            if (!std::isfinite(a))
                return b;
            if (!std::isfinite(b))
                return a;
            double m = std::max(a, b);
            return m + std::log1p(std::exp(std::min(a, b) - m));
        };
        if (canZ && canP) {
            zl.zhi = zm;
            zr.zlo = zm;
            pl.phihi = pm;
            pr.philo = pm;
            const auto zleft = bound(zl), zright = bound(zr), pleft = bound(pl), pright = bound(pr);
            if (addRate(zleft.rate, zright.rate) <= addRate(pleft.rate, pright.rate)) {
                if (std::isfinite(zleft.rate))
                    pending.push(zleft);
                if (std::isfinite(zright.rate))
                    pending.push(zright);
            } else {
                if (std::isfinite(pleft.rate))
                    pending.push(pleft);
                if (std::isfinite(pright.rate))
                    pending.push(pright);
            }
        } else if (canZ) {
            zl.zhi = zm;
            zr.zlo = zm;
            for (auto c : {zl, zr}) {
                auto n = bound(c);
                if (std::isfinite(n.rate))
                    pending.push(n);
            }
        } else {
            pl.phihi = pm;
            pr.philo = pm;
            for (auto c : {pl, pr}) {
                auto n = bound(c);
                if (std::isfinite(n.rate))
                    pending.push(n);
            }
        }
    }
    boundaryCheck(result);
    return result;
}
} // namespace incoming
