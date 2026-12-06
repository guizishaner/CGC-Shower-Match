// Generate small-x PB radiation and apply recoil to the hard descendants.
// Built with PB_RESUME=1 as pb_resume, which continues a retained PB history.
#include "pb_recoil.hpp"
#include "pb_resume.hpp"
#ifndef PB_RESUME
#define PB_RESUME 0
#endif
// Continuation adds the certified support and scale bounds, the eight-refinement
// panel limit and the optional retained trace, and leaves timeScore unassigned.
constexpr bool resume = PB_RESUME;
// Write ACTIVE.tsv, PB_history.tsv and summary.tsv for the final PB chain q, attaching each PB
// gluon to the target colour lines, and check four-momentum, mass shells and colour closure.
void writePBResult(const PhysicalBudget &budget, const incoming::Chain &q, int targetCol,
                   int targetAcol, double q0, double V, double kx, double ky,
                   double maxAcceptWeight, const std::string &out) {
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
        auto [col, acol] = attachTargetColour(rows, e.p, targetCol, targetAcol, reserve);
        Row p{{"index", std::to_string(++reserve)},
              {"name", "PB_" + std::to_string(j)},
              {"pdg", "21"},
              {"col", std::to_string(col)},
              {"acol", std::to_string(acol)},
              {"m", "0"},
              {"origin", "PB_real"},
              {"owner", std::to_string(j)},
              {"native_floor", cgcSetting(q0)},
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
      << "\nPB_trials\t" << q.trials << "\nmax_accept_weight\t" << maxAcceptWeight
      << "\nclosure\t" << closure << "\nshell\t" << shell << "\ncolour_closed\t" << colour
      << "\nQA_x\t" << qx << "\nQA_y\t" << qy << "\nlatent_initial_Kx\t" << kx
      << "\nlatent_initial_Ky\t" << ky << "\nlatent_PB_parent_Kx\t" << kx + qx
      << "\nlatent_PB_parent_Ky\t" << ky + qy << "\nphysical_hard_px\t" << hard.px()
      << "\nphysical_hard_py\t" << hard.py() << "\nPB_ancestor_x\t" << q.xEnd
      << "\nnew_target_primordial_draws\t0\nmatching_rebuilt\t0\n";
    s.flush();
    if (closure > 1e-12 || shell > 1e-12 || !colour)
        throw std::runtime_error("PB physical recoil final gate");
}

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
        writePBResult(budget, q, targetCol, targetAcol, cfg.Q0, V, kx, ky, shower.maxAcceptWeight, out);
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "PB_RECOIL_FAILURE " << e.what() << '\n';
        return 2;
    }
}
