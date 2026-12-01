// Realize the selected PYTHIA projectile splitting on the hard final-state group.
#pragma once

namespace {
Hook* activeRecoil = nullptr;

struct LightFront {
    long double plus = 0, minus = 0, x = 0, y = 0;

    LightFront& operator+=(const LightFront& v) {
        plus += v.plus;
        minus += v.minus;
        x += v.x;
        y += v.y;
        return *this;
    }

    Vec4 vector() const {
        return Vec4(double(x), double(y), double((plus - minus) / 2), double((plus + minus) / 2));
    }

    long double mass2() const { return plus * minus - x*x - y*y; }
};

LightFront coordinates(const Vec4& p) {
    return {(long double)p.e() + p.pz(), (long double)p.e() - p.pz(), p.px(), p.py()};
}

LightFront onShellCoordinates(const Vec4& p, long double mass) {
    auto v = coordinates(p);
    const long double mt2 = mass*mass + v.x*v.x + v.y*v.y;
    if (v.plus > v.minus) v.minus = mt2/v.plus;
    else v.plus = mt2/v.minus;
    return v;
}

LightFront hardMomentum(const Event& e) {
    LightFront P;
    int count = 0;
    for (int i = 5; i < e.size(); ++i)
        if (e[i].isFinal() && activeRecoil->inherited(e, i).name == "hard") {
            ++count;
            P += onShellCoordinates(e[i].p(), e[i].m());
        }
    if (!count || P.plus <= 0 || P.minus <= 0 ||
        P.mass2() < -1e-12L * (P.plus * P.minus))
        throw std::runtime_error("The physical hard group is not future-directed");
    return P;
}
}

bool cgcHardRecoilInstalled() { return activeRecoil != nullptr; }

std::pair<double, double> cgcHardRecoilPair(const Event& e, int incoming) {
    const auto P = hardMomentum(e);
    return {double(std::max(0.L, P.mass2())), double(coordinates(e[incoming].p()).plus * P.minus)};
}

int cgcTimeRecoilPartner(const Event& e, const PartonSystems& systems,
                        int radiator, int nativeRecoiler, int tag, int sign) {
    auto origin = [&](int i) { return activeRecoil->inherited(e, i).name; };
    if (origin(radiator) == "beam_recoil" || origin(radiator) == "fake_endpoint"
        || origin(radiator) == "target_fsr") return 0;
    const bool hardRadiator = origin(radiator) == "hard";
    int colourPartner = 0, nearest = 0, target = 0;
    double minimum = std::numeric_limits<double>::infinity();
    for (int j = 0; j < systems.sizeOut(0); ++j) {
        int i = systems.getOut(0, j);
        if (i == radiator || !e[i].isFinal()) continue;
        auto name = origin(i);
        bool matches = (sign > 0 ? e[i].acol() : e[i].col()) == tag;
        if (name == "target_fsr") target = i;
        if (name != "hard" && (hardRadiator || name != "large_ISR")) continue;
        if (matches && (hardRadiator || name == "large_ISR")) colourPartner = i;
        double distance = e[i].p() * e[radiator].p() - e[i].m() * e[radiator].m();
        if (distance < minimum) {
            minimum = distance;
            nearest = i;
        }
    }
    if (colourPartner) return colourPartner;
    if (nearest) return nearest;
    if (hardRadiator) return target;
    throw std::runtime_error("No physical FSR recoiler for native index " + std::to_string(radiator) +
                             " (original recoiler " + std::to_string(nativeRecoiler) + ")");
}

// Only the QCD families enabled in the frozen large-x clock can reach this function.
std::pair<std::pair<int, int>, std::pair<int, int>>
isrColours(Event& e, Rndm& rng, const SpaceDipoleEnd& d, int col, int acol) {
    int mc = col, ma = acol, ec = 0, ea = 0;
    if (d.idSister == 21) {
        if (d.idMother > 0 && (d.idMother != 21 || rng.flat() < .5)) {
            mc = e.nextColTag();
            ec = mc;
            ea = col;
        } else {
            ma = e.nextColTag();
            ec = acol;
            ea = ma;
        }
    } else if (d.idDaughter == 21) {
        if (d.idMother > 0) {
            ma = 0;
            ec = acol;
        } else {
            mc = 0;
            ea = col;
        }
    } else if (d.idMother == 21 && d.idDaughter == -d.idSister) {
        if (d.idDaughter > 0) {
            ma = e.nextColTag();
            ea = ma;
        } else {
            mc = e.nextColTag();
            ec = mc;
        }
    } else {
        throw std::runtime_error("Unexpected ISR QCD flavour transition");
    }
    return {{mc, ma}, {ec, ea}};
}

bool commitHardISR(SimpleSpaceShower& shower, Event& e, Pythia& p, Hook& hook) {
    const auto d = shower.cgcCandidate();
    const auto P = hardMomentum(e);
    const int daughter = p.partonSystems.getInA(0);
    const auto a = coordinates(e[daughter].p());
    if (d.idDaughter != e[daughter].id() || d.side != 1)
        throw std::runtime_error("Unexpected branch from the target or stale projectile");
    const double scale = std::sqrt(d.pT2);
    const long double mass2 = std::max(0.L, P.mass2());
    const long double parentPlus = a.plus / d.z;
    const long double kminus = (d.Q2 + d.m2Sister) / parentPlus;
    const long double u = kminus / P.minus;
    const long double rad2 = (1 - u) * ((1 - d.z)*d.Q2 - d.z*d.m2Sister) - u*u*mass2;
    const double phi = 2 * M_PI * p.rndm.flat();
    auto record = [&](const std::string& decision, double qt, double closure = 0., double dm = 0.,
                      double dt = 0., double dphi = 0.) {
        ++hook.calls;
        if (decision != "ACCEPT") ++hook.vetoes;
        hook.hardISRLog << scale << '\t' << d.z << '\t' << phi << '\t' << d.xMo << '\t'
                        << d.xMo*d.z << '\t' << qt << '\t' << double(u) << '\t'
                        << std::sqrt(std::max(0., double(rad2))) << '\t' << closure << '\t'
                        << dm << '\t' << dt << '\t' << dphi << '\t' << decision << '\n';
        hook.log << hook.calls << "\t1\t" << d.idMother << '\t' << d.idDaughter << '\t'
                 << d.idSister << '\t' << scale << '\t' << qt << '\t' << decision << '\t'
                 << closure << '\n';
        return decision == "ACCEPT";
    };
    if (hook.firstQG || (hook.matched && hook.acceptedISR == 0 && hook.acceptedF == 0))
        if (d.idMother != hook.originalIncoming || d.idSister != 21)
            return record("OUTSIDE_FIRST_QG_FAMILY", 0.);
    if (!(u > 0 && u < 1 && rad2 > 0))
        return record("HARD_PHASE_SPACE_VETO", 0.);
    if (std::abs(double(rad2) - d.pT2corr) > 1e-9 * std::max(1., d.pT2corr))
        throw std::runtime_error("ISR candidate and exact hard recoil have different virtualities");
    const long double r = std::sqrt(rad2);
    LightFront k{0, kminus, u*P.x + r*std::cos(phi), u*P.y + r*std::sin(phi)};
    const long double qt2 = k.x*k.x + k.y*k.y;
    k.plus = (qt2 + d.m2Sister) / k.minus;
    const double qt = std::sqrt(qt2);
    if (qt < parameters().number("Q_stop_I")) return record("BIRTH_FLOOR_VETO", qt);
    if (qt > hook.cap) return record("BIRTH_CAP_VETO", qt);
    if (hook.births.size() + hook.acceptedF >= size_t(hook.limit))
        return record("EMISSION_LIMIT_VETO", qt);

    const LightFront newA{parentPlus, 0, 0, 0};
    const LightFront conserved{P.plus + parentPlus - a.plus - k.plus, P.minus - k.minus,
                               P.x - k.x, P.y - k.y};
    auto desired = conserved;
    // Compute the potentially small plus component without subtracting the emitted plus.
    desired.plus = (mass2 + desired.x*desired.x + desired.y*desired.y) / desired.minus;
    if (desired.plus <= 0 || desired.minus <= 0)
        return record("HARD_PHASE_SPACE_VETO", qt);
    LightFront all;
    for (int i = 5; i < e.size(); ++i) if (e[i].isFinal()) all += coordinates(e[i].p());
    all.plus += parentPlus - a.plus;
    auto lab = frame(all.vector(), -hook.y);
    if (!hook.budgetAvailable(HP(lab.e()) + lab.pz(), HP(lab.e()) - lab.pz(),
                              HP(lab.px()), HP(lab.py()), d.idMother))
        return record("INCLUSIVE_BUDGET_VETO", qt);

    std::vector<std::pair<int, Vec4>> moved;
    LightFront actual;
    for (int j = 0; j < p.partonSystems.sizeOut(0); ++j) {
        const int i = p.partonSystems.getOut(0, j);
        if (!e[i].isFinal()) throw std::runtime_error("Stale ISR outgoing index");
        if (hook.inherited(e, i).name != "hard") continue;
        const auto v = onShellCoordinates(e[i].p(), e[i].m());
        const long double f = v.plus / P.plus;
        LightFront w{f * desired.plus, 0, v.x - f*k.x, v.y - f*k.y};
        w.minus = (w.x*w.x + w.y*w.y + (long double)e[i].m()*e[i].m()) / w.plus;
        const Vec4 rounded = w.vector();
        // Recover the small light-cone component on shell. Subtracting two
        // nearly equal binary64 components spoils this invariant check.
        actual += onShellCoordinates(rounded, e[i].m());
        moved.emplace_back(j, rounded);
    }
    const Vec4 actualVector = actual.vector();
    const double closure = residual(actualVector - conserved.vector()) / norm(P.vector() + newA.vector());
    const double dm = std::abs(double(actual.mass2() - P.mass2())) / std::max(1.L, P.plus*P.minus);
    const double tInverse = (1 - d.z) * (parentPlus * onShellCoordinates(k.vector(), d.mSister).minus - d.m2Sister);
    const double dt = std::abs(tInverse - (1 - d.z)*d.Q2) / std::max(1., d.pT2);
    const auto phiInverse = std::atan2(k.y - u*P.y, k.x - u*P.x);
    const double dphi = std::abs(std::remainder(phiInverse - phi, 2 * M_PI));
    if (std::max({closure, dm, dt, dphi}) > 1e-12) {
        record("ISR_EXACT_MAP_REJECTED", qt, closure, dm, dt, dphi);
        throw std::runtime_error("Exact hard ISR recoil or inverse-virtuality gate failed");
    }

    // Keep the old momenta accessible in the event record and preserve final ordering.
    const auto tags = isrColours(e, p.rndm, d, e[daughter].col(), e[daughter].acol());
    const int mother = e.append(d.idMother, -41, 1, 0, 0, 0,
                                tags.first.first, tags.first.second, newA.vector(), 0., e[daughter].scale());
    std::map<int, Vec4> newMomenta(moved.begin(), moved.end());
    for (int j = 0; j < p.partonSystems.sizeOut(0); ++j) {
        const int i = p.partonSystems.getOut(0, j);
        const int copy = e.copy(i, 44);
        if (auto v = newMomenta.find(j); v != newMomenta.end()) e[copy].p(v->second);
        p.partonSystems.setOut(0, j, copy);
    }
    const int emitted = e.append(d.idSister, 43, mother, 0, 0, 0,
                                 tags.second.first, tags.second.second, k.vector(), d.mSister, scale);
    e[mother].daughters(emitted, daughter);
    e[daughter].mothers(mother, 0);
    e[1].daughter1(mother);
    p.partonSystems.setInA(0, mother);
    p.partonSystems.addOut(0, emitted);
    shower.cgcAdvance(mother, e);
    hook.births.push_back({emitted, scale, qt});
    hook.origin[emitted] = {parameters().number("Q_stop_I"), scale, qt, "large_ISR", emitted};
    return record("ACCEPT", qt, closure, dm, dt, dphi);
}
