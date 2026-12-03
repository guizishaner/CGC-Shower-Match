// Generate small-x PB radiation and apply recoil to the hard descendants.
// Built with PB_RESUME=1 as pb_resume, which continues a retained PB history.
#include "parameters.hpp"
// Own unchanged PB/TMD kernel + explicit hard-descendant recoil adapter.
// The hard-descendant recoil and residual beam budget are solved together.
#include "event_io.hpp"
#include "event.hpp"
#include "pb_shower.hpp"
#include "pb_density.hpp"
#include "pb_density.hpp"
#include <set>
using namespace Pythia8;
using cgc8::Row;
struct PhysicalBudget {
    std::vector<Row> original;
    std::vector<int> group, other, ai, bi;
    std::vector<cgc8::Leg> legs;
    std::vector<cgc8::BeamBudgetLeg> a, b;
    double ax = 0, ay = 0;
    explicit PhysicalBudget(std::vector<Row> input) : original(std::move(input)) {
        for (int i = 0; i < int(original.size()); ++i) {
            auto &r = original[i];
            auto v = cgc8::momentum(r);
            std::string role = r.at("origin");
            if (role == "remnant_projectile") {
                ai.push_back(i);
                ax += v.px();
                ay += v.py();
            } else if (role == "remnant_target")
                bi.push_back(i);
            else if (!r.count("recoil_group") || r.at("recoil_group") == "hard_descendants") {
                group.push_back(i);
                legs.push_back({v, std::stod(r.at("m"))});
            } else
                other.push_back(i);
        }
        auto shape = [&](const std::vector<int> &ids, int sign,
                         std::vector<cgc8::BeamBudgetLeg> &out) {
            if (ids.empty())
                throw std::runtime_error("PB recoil needs an explicit beam-budget profile");
            long double large = 0, x = 0, y = 0;
            for (int i : ids) {
                auto p = cgc8::momentum(original[i]);
                large += (long double)p.e() + sign * (long double)p.pz();
                x += p.px();
                y += p.py();
            }
            for (int i : ids) {
                auto &r = original[i];
                auto p = cgc8::momentum(r);
                out.push_back({std::stoi(r.at("pdg")), std::stoi(r.at("col")),
                               std::stoi(r.at("acol")), std::stod(r.at("m")),
                               double(((long double)p.e() + sign * (long double)p.pz()) / large),
                               double(p.px() - x / ids.size()), double(p.py() - y / ids.size()),
                               p});
            }
        };
        shape(ai, 1, a);
        shape(bi, -1, b);
        Vec4 sum;
        for (auto &r : original)
            sum += cgc8::momentum(r);
        if (group.empty() || cgc8::maximum(sum - Vec4(0, 0, 0, cgcEnergy())) / cgcEnergy() > 1e-12)
            throw std::runtime_error("Initial PB physical ledger gate");
    }
    bool mapped(const incoming::Chain &q, std::vector<Row> *output = nullptr) const {
        if (q.emissions.empty()) {
            if (output)
                *output = original;
            return true;
        }
        double qx = 0, qy = 0;
        Vec4 emitted;
        for (auto e : q.emissions) {
            qx += e.p.px();
            qy += e.p.py();
            emitted += e.p;
        }
        auto moved = cgc8::recoil(legs, -qx, -qy);
        Vec4 real = cgc8::total(moved) + emitted;
        for (int i : other)
            real += cgc8::momentum(original[i]);
        auto A = a, B = b;
        if (!cgc8::closeBeamBudget(A, B, Vec4(0, 0, 0, cgcEnergy()) - real, ax, ay))
            return false;
        if (output) {
            *output = original;
            for (size_t j = 0; j < group.size(); ++j)
                cgc8::setMomentum(output->at(group[j]), moved[j].p);
            for (size_t j = 0; j < ai.size(); ++j)
                cgc8::setMomentum(output->at(ai[j]), A[j].p);
            for (size_t j = 0; j < bi.size(); ++j)
                cgc8::setMomentum(output->at(bi[j]), B[j].p);
        }
        return true;
    }
};
#include "pb_recoil.hpp"
#include "pb_resume.hpp"
#include "pb_recoil.hpp"
#include "pb_recoil.hpp"
#ifndef PB_RESUME
#define PB_RESUME 0
#endif
// Continuation adds the certified support and scale bounds, the eight-refinement
// panel limit and the optional retained trace, and leaves timeScore unassigned.
constexpr bool resume = PB_RESUME;
int main(int argc, char **argv) {
    try {
        if (argc != 6 && !(resume && argc == 7))
            throw std::runtime_error(resume ? "active meta parameters output zero|one|full [exact_trace]"
                                            : "active meta parameters output zero|one|full");
        parameters().load(argv[3]);
        std::string out = argv[4], mode = argv[5];
        if (mode != "zero" && mode != "one" && mode != "full")
            throw std::runtime_error("PB mode");
        PhysicalBudget budget(cgc8::readTable(argv[1]));
        std::ifstream meta(argv[2]);
        std::string key;
        unsigned seed;
        double x, kx, ky, V, start;
        int targetCol, targetAcol;
        meta >> key >> seed >> x >> kx >> ky >> V >> start >> targetCol >> targetAcol;
        if (!meta || seed == 0 || !(x > 0 && x < 1 && V >= 0 && start >= 0))
            throw std::runtime_error("PB recoil metadata");
        auto alpha = [](double t) { return sharedCoupling()(t); };
        const incoming::NativePBInputs inputs;
        const auto &density = inputs.density();
        tmdshower::Config cfg;
        cfg.rootS = cgcEnergy();
        cfg.Q0 = parameters().number("Q_stop_I");
        cfg.zMax = parameters().number("pb_z_max");
        cfg.maxTry = parameters().integer("pb_trial_limit");
        cfg.maxBranch = parameters().integer("pb_branch_limit");
        cfg.firstOnly = mode == "one";
        if (resume)
            cfg.panelRefinementLimit = 8;
        std::ofstream trials(out + "/PB_trials.tsv");
        trials << std::setprecision(17);
        incoming::trialHeader(trials);
        if (resume)
            trials.flush();
        incoming::Chain current;
        current.seedX = current.xEnd = x;
        current.idEnd = 21;
        auto physical = [&](const incoming::Chain &q) {
            for (auto e : q.emissions) {
                double qt = e.p.pT();
                if (e.p.pz() > 0 || qt < cfg.Q0 || qt > V)
                    return false;
            }
            return budget.mapped(q);
        };
        auto accepted = [&](const incoming::Chain &q) {
            if (!physical(q))
                return false;
            current = q;
            return true;
        };
        auto envelope = [&](double xx, double X, double Y, double lo, double hi) {
            RecoilSupport support(budget, current, xx, V);
            std::vector<tmdshower::EnvelopeCell> result;
            for (auto interval : resume ? certifiedRecoilIntervals(support, lo, hi)
                                        : support.intervals(lo, hi)) {
                auto cells = incoming::targetEnvelope(
                    density, xx, X, Y, lo, hi, cfg.Q0, cfg.zMax, cfg.rootS, V, interval.first,
                    interval.second,
                    [&](double l, double h, double zl, double zh, double pl, double ph) {
                        return resume ? certifiedRecoilPossible(support, l, h, zl, zh, pl, ph)
                                      : support.possible(l, h, zl, zh, pl, ph);
                    },
                    [&](double mu, double z, double phi) {
                        if (!(z > xx && z < 1))
                            return false;
                        double qt = (1 - z) * mu;
                        incoming::Chain q = current;
                        q.emissions.push_back(
                            incoming::makeEmission(21, 21, 21, -1, xx, z, mu, qt * std::cos(phi),
                                                   qt * std::sin(phi), cgcEnergy()));
                        q.xEnd = xx / z;
                        return physical(q);
                    },
                    inputs.proposalCellBudget(), !resume);
                result.insert(result.end(), cells.begin(), cells.end());
            }
            return result;
        };
        tmdshower::SavedPBPrefix saved;
        if (resume && argc == 7) {
            saved = resumeTrace(argv[6], seed, x, kx, ky, physical, out);
            current = saved.chain;
            cfg.maxTry = saved.chain.trials + parameters().integer("pb_trial_limit");
        }
        tmdshower::TMDShower shower(
            cfg,
            [&](double xx, double k2, double xp, double kp2, double mu) {
                return density.numberLogs(xx, k2, xp, kp2, mu);
            },
            alpha, seed, physical, envelope,
            [&](const incoming::Trial &t) {
                incoming::writeTrial(trials, key, "small", t);
                if (resume)
                    trials.flush();
            });
        if (resume)
            shower.setScaleUpper([&](const incoming::Chain &chain, double q0) {
                return certifiedScaleUpper(RecoilSupport(budget, chain, chain.xEnd, V), q0);
            });
        if (resume && argc == 7)
            shower.restorePrefix(saved);
        incoming::Chain q = current;
        double analyticUpper = V + x * cgcEnergy(),
               margin = 4096 * std::numeric_limits<double>::epsilon() *
                        (1 + cgcEnergy() + start + V + x * cgcEnergy()),
               proposalStart =
                   std::min(start, std::nextafter(analyticUpper + margin,
                                                  std::numeric_limits<double>::infinity()));
        if (mode != "zero" && V > cfg.Q0 && start > cfg.Q0)
            q = shower.run(x, kx, ky, proposalStart, accepted);
        std::vector<Row> rows;
        if (!budget.mapped(q, &rows))
            throw std::runtime_error("Final PB physical recoil support failure");
        int reserve = 0;
        for (auto &r : rows)
            reserve = std::max({reserve, std::stoi(r.at("col")), std::stoi(r.at("acol")),
                                std::stoi(r.at("index"))});
        std::ofstream history(out + "/PB_history.tsv");
        history << std::setprecision(17)
                << "branch\ttrial\tx_before\tx_after\tz\tmu\tqT\tE\tpx\tpy\tpz\n";
        double qx = 0, qy = 0;
        for (size_t j = 0; j < q.emissions.size(); ++j) {
            auto e = q.emissions[j];
            qx += e.p.px();
            qy += e.p.py();
            // Attach to one of the two declared target boundary lines by the same
            // local string-mass increment criterion; old real-real links survive.
            struct Choice {
                int rem = -1, part = -1, tag = 0;
                bool remAnti = false;
                double cost = 0;
            };
            Choice best;
            best.cost = std::numeric_limits<double>::infinity();
            for (int r = 0; r < int(rows.size()); ++r)
                if (rows[r].at("origin") == "remnant_target")
                    for (bool anti : {false, true}) {
                        int tag = std::stoi(rows[r].at(anti ? "acol" : "col"));
                        if (tag != targetCol && tag != targetAcol)
                            continue;
                        for (int p = 0; p < int(rows.size()); ++p)
                            if (rows[p].at("origin").find("remnant_") != 0 &&
                                std::stoi(rows[p].at(anti ? "col" : "acol")) == tag) {
                                auto a = cgc8::momentum(rows[r]), b = cgc8::momentum(rows[p]);
                                double cost =
                                    (a + e.p).m2Calc() + (b + e.p).m2Calc() - (a + b).m2Calc();
                                if (cost < best.cost)
                                    best = {r, p, tag, anti, cost};
                            }
                    }
            if (best.rem < 0)
                throw std::runtime_error("PB target colour boundary unavailable");
            int tag = ++reserve;
            rows[best.rem][best.remAnti ? "acol" : "col"] = std::to_string(tag);
            if (targetCol == best.tag)
                targetCol = tag;
            if (targetAcol == best.tag)
                targetAcol = tag;
            Row p{{"index", std::to_string(++reserve)},
                  {"name", "PB_" + std::to_string(j)},
                  {"pdg", "21"},
                  {"col", std::to_string(best.remAnti ? tag : best.tag)},
                  {"acol", std::to_string(best.remAnti ? best.tag : tag)},
                  {"m", "0"},
                  {"origin", "PB_real"},
                  {"owner", std::to_string(j)},
                  {"native_floor", cgcSetting(cfg.Q0)},
                  {"LC_ordering_cap", cgcSetting(V)},
                  {"production_qT", cgcSetting(e.p.pT())},
                  {"native_origin_upper", cgcSetting(e.p.pT())}};
            cgc8::setMomentum(p, e.p);
            rows.push_back(p);
            history << j << '\t' << e.trial << '\t' << e.xBefore << '\t' << e.xAfter << '\t' << e.z
                    << '\t' << e.scale << '\t' << e.p.pT() << '\t' << e.p.e() << '\t' << e.p.px()
                    << '\t' << e.p.py() << '\t' << e.p.pz() << '\n';
        }
        cgc8::writeActive(out + "/ACTIVE.tsv", rows);
        Vec4 sum, hard;
        double shell = 0;
        std::map<int, int> colours;
        for (auto &r : rows) {
            auto p = cgc8::momentum(r);
            sum += p;
            double m = std::stod(r.at("m"));
            shell = std::max(shell, std::abs(p.m2Calc() - m * m) / std::max(1., p.e() * p.e()));
            if (r.at("origin").find("remnant_") != 0 && r.at("origin") != "PB_real")
                hard += p;
            if (std::stoi(r.at("col")))
                ++colours[std::stoi(r.at("col"))];
            if (std::stoi(r.at("acol")))
                --colours[std::stoi(r.at("acol"))];
        }
        bool colour = true;
        for (auto p : colours)
            if (p.second)
                colour = false;
        double closure = cgc8::maximum(sum - Vec4(0, 0, 0, cgcEnergy())) / cgcEnergy();
        std::ofstream s(out + "/summary.tsv");
        s << std::setprecision(17) << "key\tvalue\nPB_count\t" << q.emissions.size()
          << "\nPB_trials\t" << q.trials << "\nmax_accept_weight\t" << shower.maxAcceptWeight
          << "\nclosure\t" << closure << "\nshell\t" << shell << "\ncolour_closed\t" << colour
          << "\nQA_x\t" << qx << "\nQA_y\t" << qy << "\nlatent_initial_Kx\t" << kx
          << "\nlatent_initial_Ky\t" << ky << "\nlatent_PB_parent_Kx\t" << kx + qx
          << "\nlatent_PB_parent_Ky\t" << ky + qy << "\nphysical_hard_px\t" << hard.px()
          << "\nphysical_hard_py\t" << hard.py() << "\nPB_ancestor_x\t" << q.xEnd
          << "\nnew_target_primordial_draws\t0\nmatching_rebuilt\t0\n";
        s.flush();
        if (closure > 1e-12 || shell > 1e-12 || !colour)
            throw std::runtime_error("PB physical recoil final gate");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "PB_RECOIL_FAILURE " << e.what() << '\n';
        return 2;
    }
}
