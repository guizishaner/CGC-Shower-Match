// Evolve the final gluon and its descendants on a closed fake-endpoint string.
#include "Pythia8/ShowerModel.h"
#include "fsr_candidate_cutoff.hpp"
#include "fsr_roundoff.hpp"
#include "io.hpp"
#include "shared_coupling.hpp"
#include <memory>

using namespace Pythia8;

class GluonHook : public UserHooks {
  public:
    int accepted = 0;
    double lcLimit = 0.;
    std::map<int, int> roots;

    void setScale(double scale) { infoPtr->setPTnow(scale); }

    int root(const Event &event, int i) const {
        while (i > 0) {
            auto assigned = roots.find(i);
            if (assigned != roots.end()) return assigned->second;
            const int parent = event[i].mother1();
            if (parent >= i) throw std::runtime_error("Invalid gluon FSR ancestry");
            i = parent;
        }
        throw std::runtime_error("Gluon FSR has no source parton");
    }

    bool canVetoFSREmission() override { return true; }
    bool doVetoFSREmission(int old, const Event &raw, int, bool) override {
        std::vector<int> daughters;
        for (int i = old; i < raw.size(); ++i)
            if (raw[i].statusAbs() == 51) daughters.push_back(i);
        if (daughters.size() != 2)
            throw std::runtime_error("Unexpected gluon FSR topology");
        if (root(raw, raw[daughters[0]].mother1()) != 0) return true;
        Event fixed = raw;
        cgc8::closeFSRRoundoff(fixed, old);
        const auto a = fixed[daughters[0]].p(), b = fixed[daughters[1]].p();
        const long double ap = (long double)a.e()+a.pz(), bp = (long double)b.e()+b.pz();
        const long double z = ap/(ap+bp);
        const double lc = std::hypot((1-z)*a.px()-z*b.px(), (1-z)*a.py()-z*b.py());
        if (!std::isfinite(lc) || lc > lcLimit) return true;
        for (int i : daughters) roots[i] = 0;
        lcLimit = lc;
        ++accepted;
        return false;
    }
};

std::vector<cgc8::Row> evolve(Pythia &p, GluonHook &hook, const std::vector<cgc8::Row> &entry,
                              long seed, double stop, double &closure, double &shell) {
    if (entry.size() != 3 || entry[0].at("pdg") != "21")
        throw std::runtime_error("An isolated hard gluon and two endpoint rows are required");
    auto &event = p.event;
    event.reset();
    p.rndm.init(1 + seed % 900000000);
    hook.accepted = 0;
    hook.roots.clear();
    hook.lcLimit = std::stod(entry[0].at("LC_ordering_cap"));
    const double start = std::stod(entry[0].at("native_origin_upper"));
    Vec4 reference;
    int reserve = 0;
    for (size_t j = 0; j < entry.size(); ++j) {
        const auto &r = entry[j];
        const int col = std::stoi(r.at("col")), acol = std::stoi(r.at("acol"));
        reserve = std::max({reserve,col,acol});
        const auto v = cgc8::momentum(r);
        const int i = event.append(std::stoi(r.at("pdg")), 23, col, acol, v, std::stod(r.at("m")));
        event[i].scale(j == 0 ? start : 0.);
        reference += v;
        hook.roots[i] = j;
    }
    event[0].p(reference);
    event[0].m(reference.mCalc());
    event.initColTag(reserve);
    p.partonSystems.clear();
    p.partonSystems.addSys();
    const int sys = 0;
    p.partonSystems.setSHat(sys, reference.m2Calc());
    p.partonSystems.setPTHat(sys, start);
    for (int i = 1; i < event.size(); ++i) p.partonSystems.addOut(sys,i);
    auto shower = p.getShowerModelPtr()->getTimeShower();
    shower->init();
    shower->prepareGlobal(event);
    shower->prepare(sys,event,true);
    double top = start;
    for (int attempt = 0; top > stop; ++attempt) {
        if (attempt == 4096) throw std::runtime_error("Gluon FSR trial budget exceeded");
        const double next = shower->pTnext(event, top, stop, attempt == 0, false);
        if (!(next > stop)) break;
        top = next;
        hook.setScale(next);
        const auto rootsBefore = hook.roots;
        const int acceptedBefore = hook.accepted, old = event.size();
        const double limitBefore = hook.lcLimit;
        if (shower->branch(event,false)) {
            cgc8::closeFSRRoundoff(event,old);
            shower->prepare(sys,event,true);
        } else {
            hook.roots = rootsBefore;
            hook.accepted = acceptedBefore;
            hook.lcLimit = limitBefore;
        }
    }
    Vec4 total;
    std::map<int,int> colours;
    std::vector<cgc8::Row> rows;
    shell = 0.;
    for (int i = 1; i < event.size(); ++i) {
        const auto &p = event[i];
        if (!p.isFinal()) continue;
        const int source = hook.root(event,i);
        auto row = entry.at(source);
        cgc8::setMomentum(row,p.p());
        row["m"] = cgc8::precise(p.m());
        row["pdg"] = std::to_string(p.id());
        row["col"] = std::to_string(p.col());
        row["acol"] = std::to_string(p.acol());
        row["index"] = std::to_string(rows.size()+1);
        rows.push_back(row);
        total += p.p();
        if (p.col()) ++colours[p.col()];
        if (p.acol()) --colours[p.acol()];
        shell = std::max(shell,std::abs(p.m2Calc()-p.m()*p.m())/std::max(1.,p.e()*p.e()));
    }
    closure = cgc8::maximum(total-reference)/std::max(1.,reference.e());
    if (rows.size() != entry.size()+hook.accepted || closure > 1e-12 || shell > 1e-12)
        throw std::runtime_error("Gluon FSR conservation or final multiplicity gate");
    for (const auto colour : colours)
        if (colour.second) throw std::runtime_error("Gluon FSR left an unclosed colour");
    return rows;
}

int main(int argc, char **argv) {
    try {
        if (argc != 5) throw std::runtime_error("Usage: batch.tsv parameters output xmldoc");
        parameters().load(argv[2]);
        Pythia p(argv[4],false);
        auto hook = std::make_shared<GluonHook>();
        p.setUserHooksPtr(hook);
        auto set = [&](const std::string &s) {
            if (!p.readString(s)) throw std::runtime_error("Rejected gluon FSR setting " + s);
        };
        for (auto s : {"ProcessLevel:all = off", "PartonLevel:ISR = off", "PartonLevel:MPI = off",
                       "HadronLevel:all = on", "TimeShower:MEcorrections = off",
                       "TimeShower:QEDshowerByQ = off", "TimeShower:QEDshowerByL = off",
                       "TimeShower:globalRecoil = off", "SpaceShower:dipoleRecoil = off",
                       "ColourReconnection:reconnect = off", "Init:showChangedSettings = off",
                       "Init:showChangedParticleData = off"})
            set(s);
        configureNativeCoupling(p);
        const double stop = parameters().number("Q_stop_F");
        set("TimeShower:pTmin = " + cgcSetting(cgc8::fsrCandidateCutoff(p.settings,stop)));
        for (int id = 1; id <= 3; ++id) set(std::to_string(id)+":m0 = 0.");
        set("4:m0 = " + cgcSetting(parameters().number("shower_charm_mass_GeV")));
        set("5:m0 = " + cgcSetting(parameters().number("shower_bottom_mass_GeV")));
        for (const auto &s : parameters().pythiaSettings) set(s);
        verifyNativeCoupling(p);
        if (!p.init() || p.info.tooLowPTmin()) throw std::runtime_error("Gluon FSR initialization");
        std::ofstream report(std::string(argv[3])+"/summary.tsv");
        report << "case\taccepted_F\tclosure\tshell\n" << std::setprecision(17);
        const auto file = cgc8::readTable(argv[1]);
        for (size_t i = 0; i < file.size();) {
            const std::string key = file[i].at("case");
            size_t after = i+1;
            while (after < file.size() && file[after].at("case") == key) ++after;
            double closure = 0., shell = 0.;
            try {
                const std::vector<cgc8::Row> entry(file.begin()+i, file.begin()+after);
                auto rows = evolve(p,*hook,entry,std::stol(file[i].at("seed")),stop,closure,shell);
                if (hook->accepted) cgc8::writeActive(std::string(argv[3])+"/"+key+".tsv",rows);
                report << key << '\t' << hook->accepted << '\t' << closure << '\t' << shell << '\n';
            } catch (const std::exception &error) {
                throw std::runtime_error(key+": "+error.what());
            }
            i = after;
        }
        if (!report) throw std::runtime_error("Could not write the gluon FSR summary");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "GLUON_FSR_FAILURE " << e.what() << '\n';
        return 2;
    }
}
