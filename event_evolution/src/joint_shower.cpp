// Evolve large-x ISR and final-state radiation on the common hard event.
#include "parameters.hpp"
// Public native SpaceShower/TimeShower scheduler for arbitrary CGC multiplicity.
// The virtual target remains an explicit physical boundary outside native ISR.
#include "Pythia8/Pythia.h"
#include "Pythia8/ShowerModel.h"
#include "LHAPDF/LHAPDF.h"
#include <boost/multiprecision/cpp_dec_float.hpp>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <memory>
#include <map>
#include <set>
#include <cstdint>
using namespace Pythia8;
#include "coupling.hpp"
#include "joint_shower.hpp"
#include "Pythia8/SimpleSpaceShower.h"
#include "event.hpp"
using HP = boost::multiprecision::cpp_dec_float_100;
using Row = std::map<std::string, std::string>;
std::vector<Row> table(std::string path) {
    std::ifstream f(path);
    if (!f)
        throw std::runtime_error("Missing input " + path);
    auto split = [](std::string s) {
        std::istringstream q(s);
        std::vector<std::string> v;
        std::string a;
        while (std::getline(q, a, '\t'))
            v.push_back(a);
        return v;
    };
    std::string s;
    std::getline(f, s);
    auto names = split(s);
    std::vector<Row> out;
    while (std::getline(f, s)) {
        if (s.empty())
            continue;
        auto v = split(s);
        if (v.size() != names.size())
            throw std::runtime_error("Input columns");
        Row r;
        for (size_t i = 0; i < v.size(); ++i)
            r[names[i]] = v[i];
        out.push_back(r);
    }
    return out;
}
HP exact(double x) {
    int e = 0;
    double f = std::frexp(x, &e);
    return HP(static_cast<std::int64_t>(std::ldexp(f, 53))) * pow(HP(2), e - 53);
}
Vec4 momentum(const Row &r) {
    return Vec4(std::stod(r.at("px")), std::stod(r.at("py")), std::stod(r.at("pz")),
                std::stod(r.at("E")));
}
Vec4 frame(const Vec4 &p, long double y) {
    long double P = ((long double)p.e() + p.pz()) * std::exp(-y),
                M = ((long double)p.e() - p.pz()) * std::exp(y);
    return Vec4(p.px(), p.py(), double((P - M) / 2), double((P + M) / 2));
}
double norm(const Vec4 &p) {
    return std::max({1., std::abs(p.e()), std::abs(p.px()), std::abs(p.py()), std::abs(p.pz())});
}
double residual(const Vec4 &p) {
    return std::max({std::abs(p.e()), std::abs(p.px()), std::abs(p.py()), std::abs(p.pz())});
}
void dump(const Event &e, std::string path) {
    std::ofstream f(path);
    f << std::setprecision(17)
      << "index\tid\tstatus\tm1\tm2\td1\td2\tcol\tacol\tE\tpx\tpy\tpz\tm\tfinal\tscale\n";
    for (int i = 0; i < e.size(); ++i) {
        auto &p = e[i];
        f << i << '\t' << p.id() << '\t' << p.status() << '\t' << p.mother1() << '\t' << p.mother2()
          << '\t' << p.daughter1() << '\t' << p.daughter2() << '\t' << p.col() << '\t' << p.acol()
          << '\t' << p.e() << '\t' << p.px() << '\t' << p.py() << '\t' << p.pz() << '\t' << p.m()
          << '\t' << p.isFinal() << '\t' << p.scale() << '\n';
    }
}
struct CountPDF : PDF {
    std::shared_ptr<::LHAPDF::PDF> member;
    long queries = 0;
    bool forbid = false;
    CountPDF(std::shared_ptr<::LHAPDF::PDF> p) : PDF(2212), member(p) {
        isSet = true;
    }
    void arm() {
        queries = 0;
        forbid = true;
        idSav = -1000000;
    }
    double alphaS(double t) override {
        return member->alphasQ2(std::max(t, member->q2Min()));
    }
    double mQuarkPDF(int id) override {
        return std::abs(id) == 4   ? member->info().get_entry_as<double>("MCharm")
               : std::abs(id) == 5 ? member->info().get_entry_as<double>("MBottom")
                                   : 0.;
    }
    void xfUpdate(int, double x, double t) override {
        ++queries;
        if (forbid)
            throw std::runtime_error("Target PDF query forbidden");
        t = std::max(t, member->q2Min());
        auto f = [&](int id) { return member->hasFlavor(id) ? member->xfxQ2(id, x, t) : 0.; };
        xg = f(21);
        xd = f(1);
        xu = f(2);
        xs = f(3);
        xc = f(4);
        xb = f(5);
        xdbar = f(-1);
        xubar = f(-2);
        xsbar = f(-3);
        xcbar = f(-4);
        xbbar = f(-5);
        xgamma = f(22);
        idSav = 9;
    }
};
struct InitOnly : LHAup {
    double roots;
    explicit InitOnly(double v) : roots(v) {}
    bool setInit() override {
        setBeamA(2212, roots / 2);
        setBeamB(2212, roots / 2);
        setStrategy(3);
        addProcess(9999, 1., 0., 1.);
        return true;
    }
    bool setEvent(int = 0) override {
        throw std::runtime_error("Hard regeneration forbidden");
    }
};
struct Birth {
    int root;
    double scale, qt;
};
struct Hook : UserHooks {
    Vec4 target;
    long double y;
    double cap, kx, ky;
    int calls = 0, vetoes = 0;
    std::map<int, HP> threshold;
    std::ofstream log;
    std::string folder;
    std::vector<Birth> births;
    Hook(Vec4 t, long double yy, double v, double x, double Y, std::string profiles,
         std::string out)
        : target(t), y(yy), cap(v), kx(x), ky(Y), folder(out) {
        for (auto r : table(profiles))
            threshold[std::stoi(r.at("pdg"))] = HP(r.at("threshold"));
        log.open(out + "/candidates.tsv");
        log << std::setprecision(17)
            << "trial\tside\tparent\tdaughter\temitted\tevolution_pT\tbirth_"
               "qT\tdecision\tresidual\n";
    }
    struct Origin {
        double floor, upper, lc;
        std::string name;
        int root;
    };
    std::map<int, Origin> origin;
    int acceptedF = 0, limit = parameters().integer("isr_trial_limit"), numericalFSRVetoes = 0,
        numericalISRVetoes = 0;
    std::ofstream hardISRLog, hardFSRLog;
    double scaleNow = 0;
    bool matched = false;
    int acceptedISR = 0;
    long double otherPlus = 0, otherMinus = 0, otherX = 0, otherY = 0;
    double endpointEnergy = 0, endpointPz = 0;
    bool budgetAvailable(const HP &P, const HP &M, const HP &X, const HP &Y, int ancestor) const {
        int n = ancestor == 21 ? 2 : 1;
        HP rp = HP(cgcEnergy()) - P - otherPlus - n * (endpointEnergy + endpointPz);
        HP rm = HP(cgcEnergy()) - M - otherMinus - n * (endpointEnergy - endpointPz);
        return rp > 0 && rm > 0 && rp * rm > pow(X + otherX, 2) + pow(Y + otherY, 2);
    }
    bool firstQG = false;
    int originalIncoming = 0;
    std::ofstream fsrLog, roundoffLog, isrRoundoffLog;
    std::vector<int> fsrParents;
    int roundoffCalls = 0, isrRoundoffCalls = 0;
    double maxRoundoff = 0, maxISRRoundoff = 0;
    void setScale(double t) {
        scaleNow = t;
        infoPtr->setPTnow(t);
    }
    Origin inherited(const Event &e, int i, int depth = 0) const {
        auto p = origin.find(i);
        if (p != origin.end())
            return p->second;
        if (i < 5 || i >= e.size() || depth > e.size())
            throw std::runtime_error("Missing native emitter ancestry");
        int m = e[i].mother1();
        if (!(m > 0 && m < i))
            throw std::runtime_error("Noncausal native emitter ancestry");
        return inherited(e, m, depth + 1);
    }
    bool canVetoFSREmission() override {
        return true;
    }
    bool doVetoFSREmission(int old, const Event &raw, int, bool) override {
        int rawParent = -1;
        for (int i = old; i < raw.size(); ++i)
            if (raw[i].statusAbs() == 51) {
                rawParent = raw[i].mother1();
                break;
            }
        if (rawParent < 0)
            throw std::runtime_error("Missing native FSR parent");
        auto rawRoot = inherited(raw, rawParent);
        std::string quick = births.size() + acceptedF >= size_t(limit) ? "EMISSION_LIMIT_VETO"
                            : scaleNow < rawRoot.floor                 ? "ORIGIN_FLOOR_VETO"
                            : scaleNow > rawRoot.upper                 ? "PRODUCTION_UPPER_VETO"
                                                                       : "";
        if (!quick.empty()) {
            fsrLog << rawParent << '\t' << rawRoot.name << '\t' << scaleNow << "\tNA\t" << quick
                   << '\n';
            fsrLog.flush();
            return true;
        }
        Event closed = raw;
        double correction = 0;
        try {
            correction = cgc8::closeFSRRoundoff(closed, old);
        } catch (const std::runtime_error &error) {
            const std::string reason = error.what();
            if (reason != "Native FSR mismatch exceeds numerical projection support" &&
                reason != "Native FSR roundoff correction exceeds declared support" &&
                reason != "Degenerate native FSR projection" &&
                reason != "Native FSR roundoff projection did not converge")
                throw;
            // A later-shower candidate outside the UNCHANGED numerical support
            // cannot be accepted. Use the native veto/rollback mechanism and keep
            // descending the same competition clock, rather than lose the hard point.
            ++numericalFSRVetoes;
            dump(raw,
                 folder + "/NUMERIC_FSR_REJECTED_" + std::to_string(numericalFSRVetoes) + ".tsv");
            std::ofstream proof(folder + "/NUMERIC_FSR_REJECTED_" +
                                std::to_string(numericalFSRVetoes) + ".json");
            proof << "{\"reason\":\"" << reason << "\",\"scale\":" << std::setprecision(17)
                  << scaleNow << ",\"old_size\":" << old << "}\n";
            fsrLog << rawParent << '\t' << rawRoot.name << '\t' << scaleNow
                   << "\tNA\tNUMERICAL_CLOSURE_VETO\n";
            fsrLog.flush();
            return true;
        }
        const Event &e = closed;
        ++roundoffCalls;
        maxRoundoff = std::max(maxRoundoff, correction);
        Vec4 beforeSum;
        for (int i = 5; i < raw.size(); ++i)
            if (raw[i].isFinal())
                beforeSum += raw[i].p();
        double rawResidual =
            residual(beforeSum - raw[raw[1].daughter1()].p() - target) / norm(beforeSum);
        roundoffLog << roundoffCalls << '\t' << old << '\t' << rawResidual << '\t' << correction
                    << '\t' << (rawResidual <= 1e-12) << '\n';
        roundoffLog.flush();
        if (rawResidual > 1e-12 || correction > 1e-10) {
            dump(raw, folder + "/FSR_raw_" + std::to_string(roundoffCalls) + ".tsv");
            dump(e, folder + "/FSR_projected_" + std::to_string(roundoffCalls) + ".tsv");
        }
        std::vector<int> daughter;
        for (int i = old; i < e.size(); ++i)
            if (e[i].statusAbs() == 51)
                daughter.push_back(i);
        if (daughter.size() != 2)
            throw std::runtime_error("Unknown native FSR daughter topology");
        int parent = e[daughter[0]].mother1();
        auto root = inherited(e, parent);
        long double ap = (long double)e[daughter[0]].e() + e[daughter[0]].pz(),
                    bp = (long double)e[daughter[1]].e() + e[daughter[1]].pz();
        long double z = ap / (ap + bp), x = (1 - z) * e[daughter[0]].px() - z * e[daughter[1]].px(),
                    Y = (1 - z) * e[daughter[0]].py() - z * e[daughter[1]].py();
        double lc = std::sqrt(x * x + Y * Y);
        Vec4 sum;
        for (int i = 5; i < e.size(); ++i)
            if (e[i].isFinal())
                sum += e[i].p();
        int incoming = e[1].daughter1();
        if (incoming < 3)
            throw std::runtime_error("Native FSR incoming ancestry");
        double rr = residual(sum - e[incoming].p() - target) / norm(sum);
        if (rr > 1e-12) {
            dump(e, folder + "/FAILED_FSR_CANDIDATE.tsv");
            auto d = sum - e[incoming].p() - target;
            std::ofstream failure(folder + "/FAILED_FSR_GATE.tsv");
            failure << std::setprecision(17) << "key\tvalue\nrelative_residual\t" << rr
                    << "\ndelta_E\t" << d.e() << "\ndelta_px\t" << d.px() << "\ndelta_py\t"
                    << d.py() << "\ndelta_pz\t" << d.pz() << "\nincoming_index\t" << incoming
                    << "\nscale\t" << scaleNow << "\nold_size\t" << old << "\n";
            failure.flush();
            throw std::runtime_error("Native off-shell FSR physical conservation gate");
        }
        std::string decision = births.size() + acceptedF >= size_t(limit) ? "EMISSION_LIMIT_VETO"
                               : scaleNow < root.floor                    ? "ORIGIN_FLOOR_VETO"
                               : scaleNow > root.upper                    ? "PRODUCTION_UPPER_VETO"
                               : lc > root.lc                             ? "LC_UPPER_VETO"
                                                                          : "ACCEPT";
        if (decision == "ACCEPT") {
            HP P = 0, M = 0, X = 0, Y = 0;
            for (int i = 5; i < e.size(); ++i)
                if (e[i].isFinal()) {
                    auto p = frame(e[i].p(), -y);
                    P += exact(p.e()) + exact(p.pz());
                    M += exact(p.e()) - exact(p.pz());
                    X += exact(p.px());
                    Y += exact(p.py());
                }
            HP E = (P + M) / 2, Z = (P - M) / 2;
            E = sqrt(E * E + 2 * (exact(kx) * X + exact(ky) * Y) + exact(kx) * exact(kx) +
                     exact(ky) * exact(ky));
            P = E + Z;
            M = E - Z;
            auto th = threshold.find(e[incoming].id());
            if (th == threshold.end())
                throw std::runtime_error("FSR ancestor beam-budget profile missing");
            if (!budgetAvailable(P, M, X, Y, e[incoming].id()))
                decision = "INCLUSIVE_BUDGET_VETO";
        }
        if (decision == "ACCEPT") {
            root.lc = std::min(root.lc, lc);
            for (int d : daughter)
                origin[d] = root;
            ++acceptedF;
            fsrParents.push_back(parent);
            int recoiler = -1;
            for (int i = old; i < e.size(); ++i)
                if (e[i].statusAbs() == 52) recoiler = e[i].mother1();
            if (recoiler < 5 || inherited(e, recoiler).name == "beam_recoil")
                throw std::runtime_error("FSR received a beam fake or an incoming recoil partner");
            hardFSRLog << parent << '\t' << recoiler << '\t' << root.name << '\t'
                       << inherited(e, recoiler).name << '\t' << scaleNow << '\n';
        }
        fsrLog << parent << '\t' << root.name << '\t' << scaleNow << '\t' << lc << '\t' << decision
               << '\n';
        fsrLog.flush();
        return decision != "ACCEPT";
    }
    bool canVetoISREmission() override {
        return true;
    }
    bool doVetoISREmission(int old, const Event &raw, int) override {
        if (++calls > 2048)
            throw std::runtime_error("Original native candidate budget");
        int mo = -1, si = -1;
        for (int i = old; i < raw.size(); ++i) {
            if (raw[i].status() == -41)
                mo = i;
            if (raw[i].status() == 43)
                si = i;
        }
        int side = mo == old ? 1 : mo == old + 1 ? 2 : 0;
        if (side != 1 || si < 0)
            throw std::runtime_error("Unexpected target/unknown ISR branch");
        if ((firstQG || (matched && acceptedISR == 0 && acceptedF == 0)) &&
            (raw[mo].id() != originalIncoming || raw[si].id() != 21)) {
            log << calls << "\t1\t" << raw[mo].id() << '\t' << originalIncoming << '\t'
                << raw[si].id() << '\t' << raw[si].scale() << '\t' << raw[si].pT()
                << "\tOUTSIDE_FIRST_QG_FAMILY\t0\n";
            log.flush();
            return true;
        }
        Event closed = raw;
        double correction = 0;
        try {
            correction = cgc8::closeISRRoundoff(closed, mo, target);
        } catch (const std::runtime_error &error) {
            const std::string reason = error.what();
            if (firstQG)
                throw; // Born first executable/rate convention is unchanged.
            if (reason != "Native FSR mismatch exceeds numerical projection support" &&
                reason != "Native FSR roundoff correction exceeds declared support" &&
                reason != "Degenerate native FSR projection" &&
                reason != "Native FSR roundoff projection did not converge")
                throw;
            ++numericalISRVetoes;
            ++vetoes;
            dump(raw,
                 folder + "/NUMERIC_ISR_REJECTED_" + std::to_string(numericalISRVetoes) + ".tsv");
            std::ofstream proof(folder + "/NUMERIC_ISR_REJECTED_" +
                                std::to_string(numericalISRVetoes) + ".json");
            proof << "{\"reason\":\"" << reason << "\",\"scale\":" << std::setprecision(17)
                  << scaleNow << ",\"old_size\":" << old << "}\n";
            int child = raw[mo].daughter1() == si ? raw[mo].daughter2() : raw[mo].daughter1();
            Vec4 sum;
            for (int i = 5; i < raw.size(); ++i)
                if (raw[i].isFinal())
                    sum += raw[i].p();
            double rr = residual(sum - raw[mo].p() - target) / norm(sum);
            log << calls << '\t' << side << '\t' << raw[mo].id() << '\t' << raw[child].id() << '\t'
                << raw[si].id() << '\t' << raw[si].scale() << '\t' << raw[si].pT()
                << "\tNUMERICAL_CLOSURE_VETO\t" << rr << '\n';
            log.flush();
            return true;
        }
        const Event &e = closed;
        ++isrRoundoffCalls;
        maxISRRoundoff = std::max(maxISRRoundoff, correction);
        Vec4 rawSum;
        for (int i = 5; i < raw.size(); ++i)
            if (raw[i].isFinal())
                rawSum += raw[i].p();
        double rawResidual = residual(rawSum - raw[mo].p() - target) / norm(rawSum);
        isrRoundoffLog << isrRoundoffCalls << '\t' << old << '\t' << rawResidual << '\t'
                       << correction << '\t' << (rawResidual <= 1e-12) << '\n';
        isrRoundoffLog.flush();
        if (rawResidual > 1e-12 || correction > 1e-10) {
            dump(raw, folder + "/ISR_raw_" + std::to_string(isrRoundoffCalls) + ".tsv");
            dump(e, folder + "/ISR_projected_" + std::to_string(isrRoundoffCalls) + ".tsv");
        }
        int child = e[mo].daughter1() == si ? e[mo].daughter2() : e[mo].daughter1();
        Vec4 sum;
        HP P = 0, M = 0, X = 0, Y = 0;
        for (int i = 0; i < e.size(); ++i)
            if (e[i].isFinal()) {
                sum += e[i].p();
                auto p = frame(e[i].p(), -y);
                P += exact(p.e()) + exact(p.pz());
                M += exact(p.e()) - exact(p.pz());
                X += exact(p.px());
                Y += exact(p.py());
            }
        double rr = residual(sum - e[mo].p() - target) / norm(sum), qt = e[si].pT();
        if (rr > 1e-12)
            throw std::runtime_error("Native physical candidate momentum gate");
        auto th = threshold.find(e[mo].id());
        if (qt >= parameters().number("Q_stop_I") && qt <= cap && th == threshold.end())
            throw std::runtime_error("Native ancestor has no explicit beam-budget profile");
        if (P <= 0)
            throw std::runtime_error("Candidate has no real plus");
        HP E = (P + M) / 2, Z = (P - M) / 2;
        E = sqrt(E * E + 2 * (exact(kx) * X + exact(ky) * Y) + exact(kx) * exact(kx) +
                 exact(ky) * exact(ky));
        P = E + Z;
        M = E - Z;
        std::string decision = births.size() + acceptedF >= size_t(limit)    ? "EMISSION_LIMIT_VETO"
                               : qt < parameters().number("Q_stop_I")        ? "BIRTH_FLOOR_VETO"
                               : qt > cap                                    ? "BIRTH_CAP_VETO"
                               : !budgetAvailable(P, M, X, Y, e[mo].id()) ? "INCLUSIVE_BUDGET_VETO"
                                                                             : "ACCEPT";
        log << calls << '\t' << side << '\t' << e[mo].id() << '\t' << e[child].id() << '\t'
            << e[si].id() << '\t' << e[si].scale() << '\t' << qt << '\t' << decision << '\t' << rr
            << '\n';
        log.flush();
        dump(e, folder + "/candidate_" + std::to_string(calls) + ".tsv");
        if (decision == "ACCEPT") {
            births.push_back({si, e[si].scale(), qt});
            origin[si] = {parameters().number("Q_stop_I"), e[si].scale(), qt, "large_ISR", si};
        } else
            ++vetoes;
        return decision != "ACCEPT";
    }
};
int bottom(const Event &e, int i) {
    std::set<int> seen;
    while (e[i].daughter1() > 0 && e[i].daughter1() == e[i].daughter2()) {
        if (!seen.insert(i).second)
            throw std::runtime_error("Native copy cycle");
        i = e[i].daughter1();
    }
    return i;
}
// Realize the selected PYTHIA projectile splitting on the hard final-state group.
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

int main(int argc, char **argv) {
    try {
        if (argc != 11)
            throw std::runtime_error("active.tsv meta.tsv saved-rng profiles.tsv output "
                                     "originalseed xmldoc pdfdata full|zero parameters");
        parameters().load(argv[10]);
        std::string out = argv[5];
        auto meta = table(argv[2]).at(0);
        int incoming = std::stoi(meta.at("ancestor")), ic = std::stoi(meta.at("incoming_col")),
            ia = std::stoi(meta.at("incoming_acol"));
        int tc = std::stoi(meta.at("target_col")), ta = std::stoi(meta.at("target_acol"));
        double cap = std::stod(meta.at("cap"));
        std::string mode = argv[9];
        bool zero = mode == "zero", classOnly = mode == "class_only", firstI = mode == "first_I",
             matched = mode == "sq" || mode == "sq_first",
             one = mode == "one" || firstI || mode == "sq_first";
        if (mode != "full" && !zero && !classOnly && !one && !matched)
            throw std::runtime_error("Explicit native I/F mode required");
        int forced = meta.count("companion") ? std::stoi(meta.at("companion")) : 0;
        std::vector<Row> real;
        Vec4 hard;
        for (auto r : table(argv[1]))
            if (r.at("origin").find("remnant_") != 0) {
                real.push_back(r);
                hard += momentum(r);
            }
        if (real.empty())
            throw std::runtime_error("Native continuation requires physical real state");
        long double physicalPlus = 0, physicalMinus = 0;
        for (auto &r : real) {
            auto v = momentum(r);
            physicalPlus += (long double)v.e() + v.pz();
            physicalMinus += (long double)v.e() - v.pz();
        }
        const long double incomingPlus = std::stold(meta.at("projectile_plus"));
        if (!(incomingPlus > 0 && incomingPlus < cgcEnergy()))
            throw std::runtime_error("Invalid unmodified hard projectile momentum");
        long double y = .5L * std::log(incomingPlus / physicalMinus);
        double rootAux = cgcEnergy() * std::exp(-double(y));
        const long double targetPlus = physicalPlus - incomingPlus;
        Vec4 A(0, 0, double(incomingPlus / 2), double(incomingPlus / 2)),
            target(hard.px(), hard.py(), double((targetPlus - physicalMinus) / 2),
                   double((targetPlus + physicalMinus) / 2));
        auto lha = std::make_shared<InitOnly>(rootAux);
        ::LHAPDF::setPaths(std::vector<std::string>{argv[8]});
        auto member = std::shared_ptr<::LHAPDF::PDF>(
            ::LHAPDF::mkPDF(parameters().text("pdf_set"), parameters().integer("pdf_member")));
        auto pa = std::make_shared<CountPDF>(member), pb = std::make_shared<CountPDF>(member);
        auto hook = std::make_shared<Hook>(frame(target, y), y, cap, std::stod(meta.at("kick_x")),
                                           std::stod(meta.at("kick_y")), argv[4], out);
        hook->otherPlus = std::stold(meta.at("unobserved_plus"));
        hook->otherMinus = std::stold(meta.at("unobserved_minus"));
        hook->otherX = std::stold(meta.at("unobserved_x"));
        hook->otherY = std::stold(meta.at("unobserved_y"));
        hook->endpointEnergy = std::stod(meta.at("endpoint_energy"));
        hook->endpointPz = std::stod(meta.at("endpoint_pz"));
        hook->matched = matched;
        Pythia p(argv[7], false);
        auto set = [&](std::string s) {
            if (!p.readString(s))
                throw std::runtime_error("Setting refused: " + s);
        };
        for (auto s : {"Beams:frameType = 5",
                       "PartonLevel:MPI = off",
                       "PartonLevel:FSR = off",
                       "PartonLevel:ISR = on",
                       "PartonLevel:Remnants = off",
                       "HadronLevel:all = off",
                       "Check:event = off",
                       "BeamRemnants:primordialKT = off",
                       "SpaceShower:dipoleRecoil = on",
                       "SpaceShower:MEcorrections = off",
                       "SpaceShower:QEDshowerByQ = off",
                       "SpaceShower:QEDshowerByL = off",
                       "SpaceShower:weakShower = off",
                       "SpaceShower:samePTasMPI = off",
                       "SpaceShower:pTmaxMatch = 1",
                       "Init:showChangedSettings = off",
                       "Init:showChangedParticleData = off",
                       "Next:numberShowInfo = 0",
                       "Next:numberShowProcess = 0",
                       "Next:numberShowEvent = 0"})
            set(s);
        for (auto s : {"PartonLevel:FSR = on", "TimeShower:MEcorrections = off",
                       "TimeShower:QEDshowerByQ = off", "TimeShower:QEDshowerByL = off",
                       "TimeShower:QEDshowerByGamma = off",
                       "TimeShower:globalRecoil = off", "TimeShower:pTmaxMatch = 1"})
            set(s);
        const double isrStop = parameters().number("Q_stop_I");
        set("SpaceShower:pTmin = " + cgcSetting(isrStop));
        set("TimeShower:pTmin = " + cgcSetting(parameters().number("Q_stop_F")));
        configureNativeCoupling(p);
        verifyNativeCoupling(p);
        for (int id = 1; id <= 3; ++id)
            set(std::to_string(id) + ":m0 = 0.");
        set("4:m0 = " + cgcSetting(parameters().number("shower_charm_mass_GeV")));
        set("5:m0 = " + cgcSetting(parameters().number("shower_bottom_mass_GeV")));
        for (auto s : parameters().pythiaSettings)
            set(s);
        p.setLHAupPtr(lha);
        p.setPDFPtr(pa, pb);
        p.setUserHooksPtr(hook);
        if (!p.init() || p.info.tooLowPTmin())
            throw std::runtime_error("Native init or floor refused");
        BeamParticle ba = p.beamA, bb = p.beamB;
        ba.clear();
        bb.clear();
        ba.newM(ba.m() * rootAux / cgcEnergy());
        bb.newM(bb.m() * rootAux / cgcEnergy());
        auto sh = p.getShowerModelPtr()->getSpaceShower();
        sh->reassignBeamPtrs(&ba, &bb);
        sh->init(&ba, &bb);
        auto native = std::dynamic_pointer_cast<SimpleSpaceShower>(sh);
        if (!native) throw std::runtime_error("Native evolution requires the SimpleSpaceShower");
        activeRecoil = hook.get();
        auto fsr = p.getShowerModelPtr()->getTimeShower();
        fsr->reassignBeamPtrs(&ba, &bb);
        fsr->init(&ba, &bb);
        Event &e = p.event;
        e.reset();
        e[0].p(Vec4(0, 0, 0, rootAux));
        e[0].m(rootAux);
        e.append(2212, -12, 0, 0, 3, 0, 0, 0, Vec4(0, 0, rootAux / 2, rootAux / 2), 0., 0.);
        e.append(2212, -12, 0, 0, 4, 0, 0, 0, Vec4(0, 0, -rootAux / 2, rootAux / 2), 0., 0.);
        e.append(incoming, -21, 1, 0, 0, 0, ic, ia, frame(A, y), 0., cap);
        Vec4 carrier = frame(Vec4(0, 0, double(-physicalMinus / 2), double(physicalMinus / 2)), y);
        e.append(22, -21, 2, 0, 0, 0, 0, 0, carrier, 0., 0.);
        int lastColour = std::max({ic, ia, tc, ta});
        for (auto r : real) {
            lastColour = std::max({lastColour, std::stoi(r.at("col")), std::stoi(r.at("acol"))});
            int n = e.append(std::stoi(r.at("pdg")), 23, 3, 0, 0, 0, std::stoi(r.at("col")),
                             std::stoi(r.at("acol")), frame(momentum(r), y), std::stod(r.at("m")),
                             std::min(cap, std::stod(r.at("native_origin_upper"))));
            hook->origin[n] = {std::stod(r.at("native_floor")),
                               std::stod(r.at("native_origin_upper")),
                               std::stod(r.at("LC_ordering_cap")), r.at("origin"), n};
        }
        e.initColTag(lastColour);
        p.partonSystems.clear();
        p.partonSystems.addSys();
        p.partonSystems.setHard(0, true);
        p.partonSystems.setInA(0, 3);
        p.partonSystems.setInB(0, 4);
        p.partonSystems.setSHat(0, hard.m2Calc());
        p.partonSystems.setPTHat(0, cap);
        for (int i = 5; i < e.size(); ++i)
            p.partonSystems.addOut(0, i);
        ba.append(3, incoming, A.pPos() / cgcEnergy());
        bb.append(4, 22, carrier.pNeg() / rootAux);
        p.rndm.init(1 + std::stoul(argv[6]) % 900000000);
        if (std::string(argv[3]) != "ORIGINAL_SEED" && !p.rndm.readState(argv[3]))
            throw std::runtime_error("Saved native RNG missing");
        p.rndm.dumpState(out + "/rng_before.bin");
        Event physicalBefore = e;
        for (size_t i = 0; i < real.size(); ++i)
            physicalBefore[5 + i].p(momentum(real[i]));
        physicalBefore[3].p(A);
        physicalBefore[4].p(frame(carrier, -y));
        physicalBefore[0].p(Vec4(0, 0, 0, cgcEnergy()));
        physicalBefore[0].m(cgcEnergy());
        physicalBefore[1].p(Vec4(0, 0, (cgcEnergy() / 2), (cgcEnergy() / 2)));
        physicalBefore[2].p(Vec4(0, 0, -(cgcEnergy() / 2), (cgcEnergy() / 2)));
        pb->queries = 0;
        auto lookup = [&](const Event &original, int step) {
            Event view = original;
            for (int i = 0; i < view.size(); ++i) {
                if (view[i].col() == ta)
                    view[i].col(tc);
                if (view[i].acol() == ta)
                    view[i].acol(tc);
            }
            dump(view, out + "/lookup_" + std::to_string(step) + ".tsv");
            return view;
        };
        hook->limit = one ? 1 : parameters().integer("isr_trial_limit");
        hook->firstQG = firstI;
        hook->originalIncoming = incoming;
        hook->fsrLog.open(out + "/FSR_trials.tsv");
        hook->fsrLog << std::setprecision(17) << "parent\torigin\tscale\tLC_pT\tdecision\n";
        hook->roundoffLog.open(out + "/FSR_ROUNDOFF.tsv");
        hook->roundoffLog
            << std::setprecision(17)
            << "candidate\told_size\traw_global_residual\tmax_correction_GeV\traw_gate_passed\n";
        hook->isrRoundoffLog.open(out + "/ISR_ROUNDOFF.tsv");
        hook->isrRoundoffLog
            << std::setprecision(17)
            << "candidate\told_size\traw_global_residual\tmax_correction_GeV\traw_gate_passed\n";
        hook->hardISRLog.open(out + "/hard_ISR.tsv");
        hook->hardISRLog << std::setprecision(17) << "scale\tz\tphi\tparent_x\tchild_x\tkT\tu\t"
            "radius_GeV\tclosure\tmass_residual\tvirtuality_residual\tphi_residual\tdecision\n";
        hook->hardFSRLog.open(out + "/hard_FSR.tsv");
        hook->hardFSRLog << std::setprecision(17) << "parent\trecoiler\tparent_origin\trecoiler_origin\tscale\n";
        std::ofstream clocks(out + "/clocks.tsv");
        clocks << std::setprecision(17)
               << "trial\tscale\tfamily\tcommitted\taccepted_I\taccepted_F\n";
        int accepted = 0, pickedClass = 0, usedClass = 0, clockCalls = 0;
        if (!zero && cap > parameters().number("Q_stop_F")) {
            ba.xfISR(0, incoming, A.pPos() / cgcEnergy(), cap * cap);
            pickedClass = ba.pickValSeaComp();
            usedClass = pickedClass;
            if (forced) {
                bool legal = (incoming == 21 && forced == -1) ||
                             ((incoming == 1 || incoming == 2) && forced == -3) ||
                             (incoming != 21 && forced == -2);
                if (!legal)
                    throw std::runtime_error("Invalid source-bound conditional native class");
                ba[0].companion(forced);
                usedClass = ba[0].companion();
                if (usedClass != forced)
                    throw std::runtime_error("Public beam class restore refused");
            }
            pb->arm();
            p.rndm.dumpState(out + "/rng_after_class.bin");
            if (!classOnly) {
                auto view = lookup(e, 0);
                sh->prepare(0, view, true);
                fsr->prepareGlobal(view);
                fsr->prepare(0, view, true);
                double top = cap;
                const double firstClockFloor = mode == "sq_first" ? std::stod(meta.at("probe_floor")) : 0.;
                for (int i = 0; i < parameters().integer("isr_trial_limit"); ++i) {
                    ++clockCalls;
                    const double tf = firstI ? -1. : fsr->pTnext(e, top, firstClockFloor, i == 0, false);
                    const double endISR = std::max({isrStop, tf, firstClockFloor});
                    const double candidateISR =
                        top > endISR
                            ? sh->pTnext(e, top, endISR, accepted + hook->acceptedF, false)
                            : -1.;
                    // A native heavy-flavour threshold can propose below the configured cutoff.
                    const double ti = candidateISR >= endISR ? candidateISR : -1.;
                    const double t = std::max(tf, ti);
                    if (!(t > firstClockFloor))
                        break;
                    top = t;
                    hook->setScale(t);
                    size_t oldBirths = hook->births.size(), oldParents = hook->fsrParents.size();
                    int oldF = hook->acceptedF;
                    auto oldOrigins = hook->origin;
                    bool isI = ti > tf;
                    int oldSize = e.size();
                    bool ok = isI ? commitHardISR(*native, e, p, *hook) : fsr->branch(e, true);
                    if (ok) {
                        if (!isI)
                            cgc8::closeFSRRoundoff(e, oldSize);
                        auto update = lookup(e, accepted + hook->acceptedF + 1);
                        if (isI) {
                            ++accepted;
                            ++hook->acceptedISR;
                            sh->update(0, update);
                            fsr->prepare(0, update, true);
                        } else {
                            sh->update(0, update, fsr->getHasWeaklyRadiated());
                            fsr->prepare(0, update, true);
                        }
                        dump(e, out + "/accepted_" + std::to_string(accepted + hook->acceptedF) +
                                    ".tsv");
                    } else {
                        hook->births.resize(oldBirths);
                        hook->fsrParents.resize(oldParents);
                        hook->acceptedF = oldF;
                        hook->origin = oldOrigins;
                    }
                    clocks << i << '\t' << t << '\t' << (isI ? "I" : "F") << '\t' << ok << '\t'
                           << accepted << '\t' << hook->acceptedF << '\n';
                    clocks.flush();
                    if (one && accepted + hook->acceptedF == 1)
                        break;
                    if (i + 1 == parameters().integer("isr_trial_limit"))
                        throw std::runtime_error("Original 2048 native branch budget");
                }
            }
        }
        p.rndm.dumpState(out + "/rng_after.bin");
        if (!accepted && !hook->acceptedF)
            e = physicalBefore;
        else
            for (int i = 3; i < e.size(); ++i)
                e[i].p(frame(e[i].p(), -y));
        for (int i = 0; i < 3; ++i)
            e[i].p(physicalBefore[i].p());
        e[0].m(cgcEnergy());
        for (size_t i = 0; i < real.size(); ++i) {
            const auto &role = real[i].at("origin");
            if (role != "fake_endpoint" && role != "beam_recoil") continue;
            int initial = 5 + int(i), index = bottom(e, initial);
            if (!e[index].isFinal() || residual(e[index].p() - physicalBefore[initial].p()) > 1e-12)
                throw std::runtime_error("The native shower changed a fixed fake four-vector");
            e[index].p(physicalBefore[initial].p());
        }
        dump(e, out + "/after.tsv");
        Vec4 total;
        double shell = 0;
        for (int i = 0; i < e.size(); ++i)
            if (e[i].isFinal()) {
                total += e[i].p();
                shell = std::max(shell, std::abs(e[i].p().m2Calc() - e[i].m() * e[i].m()) /
                                            std::max(1., e[i].e() * e[i].e()));
            }
        int aNow = p.partonSystems.getInA(0), bNow = p.partonSystems.getInB(0);
        double rr = residual(total - e[aNow].p() - target) / norm(total),
               cs = residual(e[bNow].p() - physicalBefore[4].p()) / norm(carrier);
        double physicalRawResidual = rr, physicalRawShell = shell, physicalCorrection = 0;
        bool physicalRawPassed = rr <= 1e-12 && shell <= 1e-12;
        if (!physicalRawPassed) {
            dump(e, out + "/PHYSICAL_RAW.tsv");
            std::vector<int> ids;
            Vec4 fixed;
            for (int i = 5; i < e.size(); ++i) {
                if (!e[i].isFinal()) continue;
                auto role = hook->inherited(e, i).name;
                if (role == "hard" || role == "large_ISR") ids.push_back(i);
                else fixed += e[i].p();
            }
            auto a = e[aNow].p();
            auto goal = a + target - fixed;
            physicalCorrection = cgc8::projectRoundoff(
                e, ids, {(long double)goal.e(), (long double)goal.px(),
                         (long double)goal.py(), (long double)goal.pz()});
            total = fixed;
            shell = 0;
            for (int i : ids) {
                total += e[i].p();
                shell = std::max(shell, std::abs(e[i].p().m2Calc() - e[i].m() * e[i].m()) /
                                            std::max(1., e[i].e() * e[i].e()));
            }
            rr = residual(total - e[aNow].p() - target) / norm(total);
            dump(e, out + "/after.tsv");
        }
        if (rr > 1e-12 || shell > 1e-12 || cs != 0 || pb->queries != 0)
            throw std::runtime_error("Original native final shell/budget/target gate");
        std::ofstream mapping(out + "/roots.tsv");
        mapping
            << std::setprecision(17)
            << "kind\tinput\troot\tfinal\tbirth_scale\tbirth_qT\tfloor\tupper\tLC_cap\torigin\n";
        std::set<int> seen;
        for (int i = 5; i < e.size(); ++i)
            if (e[i].isFinal()) {
                auto root = hook->inherited(e, i);
                bool input = root.root < 5 + int(real.size());
                double scale = 0, qt = 0;
                if (!input) {
                    bool found = false;
                    for (auto b : hook->births)
                        if (b.root == root.root) {
                            scale = b.scale;
                            qt = b.qt;
                            found = true;
                        }
                    if (!found)
                        throw std::runtime_error("Missing retained ISR root");
                }
                if (!seen.insert(i).second)
                    throw std::runtime_error("Duplicate physical real parton");
                mapping << (input ? "input" : "ISR") << '\t' << (input ? root.root - 5 : -1) << '\t'
                        << root.root << '\t' << i << '\t' << scale << '\t' << qt << '\t'
                        << root.floor << '\t' << root.upper << '\t' << root.lc << '\t' << root.name
                        << '\n';
            }
        for (int i = 0; i < e.size(); ++i)
            if (e[i].isFinal() && !seen.count(i))
                throw std::runtime_error("Unretained native real parton");
        std::ofstream s(out + "/summary.tsv");
        s << std::setprecision(17) << "status\tPASS_NATIVE_EXTERNAL_TARGET_LATER_ISR\naccepted\t"
          << accepted << "\ncandidates\t" << hook->calls << "\nvetoes\t" << hook->vetoes
          << "\nancestor\t" << e[aNow].id() << "\nphysical_residual\t" << rr << "\nshell\t" << shell
          << "\ncarrier_shift\t" << cs << "\ntarget_PDF_queries\t" << pb->queries << "\ncap\t"
          << cap << "\nSpaceShower_pT0Ref\t" << p.settings.parm("SpaceShower:pT0Ref") << "\n";
        s << "hard_only_ISR\t1\nDIS_FSR_partner_policy\t1\n";
        s << "mode\t" << mode << "\nconditional_companion_requested\t" << forced
          << "\ninitial_sampled_companion\t" << pickedClass << "\ninitial_active_companion\t"
          << usedClass << "\nclock_calls\t" << clockCalls << "\naccepted_F\t" << hook->acceptedF
          << "\ninitial_real_count\t" << real.size() << "\nretained_real_count\t" << seen.size()
          << "\nmatching_rebuilt\t0\n";
        s.flush();
        s << "FSR_roundoff_candidates\t" << hook->roundoffCalls << "\nFSR_max_roundoff_GeV\t"
          << hook->maxRoundoff << "\nphysical_conservation_gate\t1e-12\n";
        s.flush();
        s << "ISR_roundoff_candidates\t" << hook->isrRoundoffCalls << "\nISR_max_roundoff_GeV\t"
          << hook->maxISRRoundoff << '\n';
        s.flush();
        s << "native_pT0Ref\t" << p.settings.parm("SpaceShower:pT0Ref") << "\nnative_ecmRef\t"
          << p.settings.parm("SpaceShower:ecmRef") << "\nnative_ecmPow\t"
          << p.settings.parm("SpaceShower:ecmPow") << "\nnative_pT0parametrization\t"
          << p.settings.mode("SpaceShower:pT0parametrization") << "\nnative_rootS\t" << rootAux
          << "\nnative_xMax\t" << ba.xMax(0) << "\nfinal_companion\t" << ba[0].companion() << "\n";
        s.flush();
        s << "final_incoming_index\t" << aNow << "\nfinal_incoming_col\t" << e[aNow].col()
          << "\nfinal_incoming_acol\t" << e[aNow].acol() << "\n";
        s.flush();
        s << "physical_raw_residual\t" << physicalRawResidual << "\nphysical_raw_shell\t"
          << physicalRawShell << "\nphysical_raw_gate_passed\t" << physicalRawPassed
          << "\nphysical_roundoff_max_GeV\t" << physicalCorrection << "\n";
        s.flush();
        if (hook->numericalFSRVetoes)
            s << "FSR_numerical_vetoes\t" << hook->numericalFSRVetoes << "\n";
        if (hook->numericalISRVetoes)
            s << "ISR_numerical_vetoes\t" << hook->numericalISRVetoes << "\n";
        s.flush();
        if (seen.size() != real.size() + accepted + hook->acceptedF ||
            (one && accepted + hook->acceptedF > 1))
            throw std::runtime_error("Native complete real-parton accounting gate");
        return 0;
    } catch (const std::exception &x) {
        std::cerr << x.what() << '\n';
        return 2;
    }
}
