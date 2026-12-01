// Map hard and beam-budget momenta while preserving four-momentum and on-shell masses.
#pragma once
#include "Pythia8/Pythia.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

// Physical CGC adapter; no shower probability or event weight is defined here.
namespace cgc8 {
struct Leg {
    Pythia8::Vec4 p;
    double m;
};
inline Pythia8::Vec4 total(const std::vector<Leg> &legs) {
    long double e = 0, x = 0, y = 0, z = 0;
    for (const auto &q : legs) {
        e += q.p.e();
        x += q.p.px();
        y += q.p.py();
        z += q.p.pz();
    }
    return Pythia8::Vec4(double(x), double(y), double(z), double(e));
}
inline double maximum(const Pythia8::Vec4 &p) {
    return std::max({std::abs(p.e()), std::abs(p.px()), std::abs(p.py()), std::abs(p.pz())});
}

// LO-DIS common rest-frame boost, applied to the WHOLE declared subsystem.
// The vector passed here is already the physical shift (-sum PB qT for PB).
// PB real particles are retained separately and are not included in `legs`.
inline std::vector<Leg> recoil(const std::vector<Leg> &legs, double dx, double dy) {
    if (legs.empty())
        throw std::runtime_error("Empty recoil subsystem");
    if (dx == 0. && dy == 0.)
        return legs; // Exact no-emission identity, without a boost.
    auto out = legs;
    if (legs.size() == 1) {
        auto &q = out[0];
        double x = q.p.px() + dx, y = q.p.py() + dy, z = q.p.pz();
        q.p = Pythia8::Vec4(x, y, z, std::sqrt(q.m * q.m + x * x + y * y + z * z));
        return out;
    }
    auto old = total(legs);
    long double mass2 = 0;
    std::vector<std::vector<long double>> dots(legs.size(), std::vector<long double>(legs.size()));
    std::vector<long double> energy(legs.size());
    long double oldE = 0, oldX = 0, oldY = 0, oldZ = 0;
    // Evaluate pair dot products without cancellation in a forward system.
    for (size_t i = 0; i < legs.size(); ++i) {
        auto pi = legs[i].p;
        long double mi = legs[i].m;
        energy[i] = std::sqrt(mi * mi + (long double)pi.px() * pi.px() +
                              (long double)pi.py() * pi.py() + (long double)pi.pz() * pi.pz());
        oldE += energy[i];
        oldX += pi.px();
        oldY += pi.py();
        oldZ += pi.pz();
        dots[i][i] = mi * mi;
        mass2 += dots[i][i];
        for (size_t j = 0; j < i; ++j) {
            auto a = legs[i].p, b = legs[j].p;
            long double A = std::hypot(std::hypot((long double)a.px(), (long double)a.py()),
                                       (long double)a.pz());
            long double B = std::hypot(std::hypot((long double)b.px(), (long double)b.py()),
                                       (long double)b.pz());
            long double ma = legs[i].m, mb = legs[j].m, E = std::sqrt(A * A + ma * ma),
                        F = std::sqrt(B * B + mb * mb), dot = E * F;
            if (A > 0 && B > 0) {
                long double ux = a.px() / A - b.px() / B, uy = a.py() / A - b.py() / B,
                            uz = a.pz() / A - b.pz() / B;
                dot = (ma * ma * B * B + mb * mb * A * A + ma * ma * mb * mb) / (E * F + A * B) +
                      A * B * (ux * ux + uy * uy + uz * uz) / 2;
            }
            dots[i][j] = dots[j][i] = dot;
            mass2 += 2 * dot;
        }
    }
    long double x = oldX + dx, y = oldY + dy, z = oldZ;
    Pythia8::Vec4 next(double(x), double(y), double(z),
                       double(std::sqrt(mass2 + x * x + y * y + z * z)));
    if (mass2 > 1e-20L) {
        // The same canonical rest-frame boost as bstback(old);bst(next), but
        // without evaluating E^2-|P|^2 in double precision. For each leg use
        // E*=P.p/M=sum_j(p_j.p)/M, with stable on-shell pair dot products.
        long double mass = std::sqrt(mass2), newE = std::sqrt(mass2 + x * x + y * y + z * z);
        for (size_t i = 0; i < out.size(); ++i) {
            long double starE = 0;
            for (auto d : dots[i])
                starE += d;
            starE /= mass;
            long double c = (energy[i] + starE) / (oldE + mass);
            auto p = legs[i].p;
            long double sx = (long double)p.px() - oldX * c, sy = (long double)p.py() - oldY * c,
                        sz = (long double)p.pz() - oldZ * c;
            long double dot = x * sx + y * sy + z * sz, b = (starE + dot / (newE + mass)) / mass;
            out[i].p = Pythia8::Vec4(double(sx + x * b), double(sy + y * b), double(sz + z * b),
                                     double((newE * starE + dot) / mass));
        }
    } else {
        // A massless collinear multiparton subsystem has no rest frame. A common
        // null rotation plus longitudinal boost gives its massless limiting map.
        long double plus = (long double)old.e() + old.pz();
        if (!(plus > 0))
            throw std::runtime_error("Null recoil requires positive plus");
        long double ux = dx / plus, uy = dy / plus,
                    lambda = ((long double)next.e() + next.pz()) / plus;
        for (auto &q : out) {
            long double pp = (long double)q.p.e() + q.p.pz(), pm = (long double)q.p.e() - q.p.pz(),
                        qx = q.p.px(), qy = q.p.py();
            pm = (pm + 2 * (ux * qx + uy * qy) + pp * (ux * ux + uy * uy)) / lambda;
            qx += pp * ux;
            qy += pp * uy;
            pp *= lambda;
            q.p =
                Pythia8::Vec4(double(qx), double(qy), double((pp - pm) / 2), double((pp + pm) / 2));
        }
    }
    if (maximum(total(out) - next) > 1e-12 * std::max(1., next.e()))
        throw std::runtime_error("Common physical recoil fails momentum gate");
    return out;
}

struct BeamBudgetLeg {
    int id = 0, col = 0, acol = 0;
    double mass = 0, share = 0, kx = 0, ky = 0;
    Pythia8::Vec4 p;
};
// Colourless beam-budget records close the residual four-momentum. They never
// enter Lund fragmentation. The existing record tags remnant_projectile and
// remnant_target are retained for compatibility with stored PB histories.
// Normalized shares and zero-sum internal kT describe the budget partition.
inline long double transverseMass(std::vector<BeamBudgetLeg> &side, double tx, double ty) {
    if (side.empty())
        throw std::runtime_error("Empty beam-budget side");
    long double sum = 0;
    for (auto &q : side) {
        if (!(q.share > 0))
            throw std::runtime_error("Invalid beam-budget share");
        sum += q.share;
    }
    long double sx = 0, sy = 0, mass = 0;
    for (auto &q : side) {
        q.share /= double(sum);
        sx += q.kx;
        sy += q.ky;
    }
    if (std::max(std::abs(sx), std::abs(sy)) > 1e-12)
        throw std::runtime_error("Beam-budget internal kT is not zero-sum");
    for (auto &q : side) {
        double x = tx / side.size() + q.kx, y = ty / side.size() + q.ky;
        q.p = Pythia8::Vec4(x, y, 0, 0);
        mass += ((long double)q.mass * q.mass + (long double)x * x + (long double)y * y) / q.share;
    }
    return mass;
}
inline bool closeBeamBudget(std::vector<BeamBudgetLeg> &a, std::vector<BeamBudgetLeg> &b,
                          const Pythia8::Vec4 &remaining, double ax, double ay) {
    long double rp = (long double)remaining.e() + remaining.pz(),
                rm = (long double)remaining.e() - remaining.pz();
    if (!(rp > 0 && rm > 0))
        return false;
    long double A = transverseMass(a, ax, ay),
                B = transverseMass(b, remaining.px() - ax, remaining.py() - ay);
    long double c = rp * rm + A - B, disc = c * c - 4 * rp * rm * A;
    if (!(disc > 0))
        return false;
    long double X = (c + std::sqrt(disc)) / (2 * rm), Y = rm - A / X;
    if (!(X > 0 && Y > 0))
        return false;
    auto fill = [](std::vector<BeamBudgetLeg> &v, long double large, int sign) {
        for (auto &q : v) {
            long double l = q.share * large, x = q.p.px(), y = q.p.py(),
                        s = ((long double)q.mass * q.mass + x * x + y * y) / l;
            q.p = Pythia8::Vec4(double(x), double(y), double(sign * (l - s) / 2),
                                double((l + s) / 2));
        }
    };
    fill(a, X, 1);
    fill(b, Y, -1);
    Pythia8::Vec4 sum;
    for (auto &q : a)
        sum += q.p;
    for (auto &q : b)
        sum += q.p;
    if (maximum(sum - remaining) > 1e-12 * std::max(1., remaining.e()))
        throw std::runtime_error("Beam-budget closure numerical gate");
    return true;
}
} // namespace cgc8
