// Continue a retained PB history on a narrow kinematic support interval.
#include "runtime_parameters.hpp"
// Same-input PB completion. Original kernels/native source are included, not edited.
#define main frozen_pb_driver_main
#include "pb_recoil_resume.cpp"
#undef main
#include "mp_boundary_veto.hpp"
#include <memory>

int main(int argc, char **argv) {
    try {
        if (argc != 7 || std::string(argv[5]) != "full")
            throw std::runtime_error("active meta parameters output full retained_trace");
        parameters().load(argv[3]);
        PhysicalBudget native(cgc8::readTable(argv[1]));
        std::ifstream meta(argv[2]);
        std::string key;
        unsigned seed;
        double x, kx, ky, V, start;
        int targetCol, targetAcol;
        meta >> key >> seed >> x >> kx >> ky >> V >> start >> targetCol >> targetAcol;
        if (!meta)
            throw std::runtime_error("PB metadata");
        tmdshower::Config cfg;
        cfg.rootS = cgcEnergy();
        cfg.Q0 = parameters().number("Q_stop_I");
        cfg.zMax = parameters().number("pb_z_max");
        cfg.maxBranch = parameters().integer("pb_branch_limit");
        auto physical = [&](const incoming::Chain &q) {
            for (auto e : q.emissions)
                if (e.p.pz() > 0 || e.p.pT() < cfg.Q0 || e.p.pT() > V)
                    return false;
            return native.mapped(q);
        };
        const std::string out = argv[4];
        auto saved = resumeTrace(argv[6], seed, x, kx, ky, physical, out);
        if (saved.chain.emissions.empty() || saved.chain.trials <= 0 || saved.rngCalls == 0)
            throw std::runtime_error(
                "Boundary continuation requires a verified nonempty stopping-time prefix");
        cfg.maxTry = saved.chain.trials + parameters().integer("pb_trial_limit");
        const incoming::NativePBInputs inputs;
        const auto &density = inputs.density();
        MPBudget budget(native, saved.chain);
        MPGeometry geometry(budget, saved.chain.xEnd);
        std::ofstream certificate(out + "/MP_CERTIFICATE.tsv");
        std::unique_ptr<MPBoundaryProof> proof;
        try {
            if (!geometry.seed(cfg.Q0, std::min(V, saved.mu))) {
                throw std::runtime_error("Initial positive apex not located");
            }
            geometry.solve();
            certificate << "item\tvalue\nmu_apex\t" << mpText(geometry.mu) << "\nq_apex\t"
                        << mpText(geometry.q) << "\nroot_g_residual\t"
                        << mpText(geometry.jet(geometry.mu, geometry.q).g)
                        << "\nshape_representation_correction\t"
                        << mpText(budget.maxShapeRepresentationCorrection) << '\n';
            proof.reset(new MPBoundaryProof(geometry, saved.mu, cfg.Q0, V, certificate));
        } catch (const std::exception &unavailable) {
            // The certificate is built before drawing any new random number. A
            // generic continuation may therefore use exactly the original prefix.
            std::cerr << "PB_BOUNDARY_NOT_APPLICABLE " << unavailable.what() << '\n';
            return 3;
        }
        certificate.flush();
        // Runtime interval certificates and actual-event gates remain below.
        auto sampled = mpBoundaryVeto(budget, geometry, *proof, saved, density, cfg, V, seed, out);
        auto chain = sampled.chain;
        if (chain.emissions.size() > std::size_t(cfg.maxBranch))
            throw std::runtime_error("Original PB branch limit");
        MPGeometry remaining(budget, chain.xEnd);
        std::ofstream empty(out + "/MP_EMPTY_FUTURE.tsv");
        empty << "item\tvalue\n";
        if (!remaining.emptyCertificate(cfg.Q0, empty))
            throw std::runtime_error(
                "FURTHER_PB_REMAINS_UNKNOWN: accepted state and RNG retained; no forced stop");
        empty << "status\tPASS_ALL_FUTURE_SUPPORT_EMPTY\n";
        empty.flush();
        auto rows = budget.mapped();
        int reserve = 0;
        for (auto r : rows)
            reserve = std::max({reserve, std::stoi(r.at("col")), std::stoi(r.at("acol")),
                                std::stoi(r.at("index"))});
        std::ofstream history(out + "/PB_history.tsv");
        history << "branch\ttrial\tx_before\tx_after\tz\tmu\tqT\tE\tpx\tpy\tpz\n";
        MP qx = 0, qy = 0;
        for (std::size_t j = 0; j < chain.emissions.size(); ++j) {
            auto e = chain.emissions[j];
            auto exact = budget.emissions[j];
            qx += exact.p.x;
            qy += exact.p.y;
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
                throw std::runtime_error("Original PB target colour boundary unavailable");
            int tag = ++reserve;
            rows[best.rem][best.remAnti ? "acol" : "col"] = std::to_string(tag);
            if (targetCol == best.tag)
                targetCol = tag;
            if (targetAcol == best.tag)
                targetAcol = tag;
            Row row{{"index", std::to_string(++reserve)},
                    {"name", "PB_" + std::to_string(j)},
                    {"pdg", "21"},
                    {"col", std::to_string(best.remAnti ? tag : best.tag)},
                    {"acol", std::to_string(best.remAnti ? best.tag : tag)},
                    {"E", mpText(exact.p.e)},
                    {"px", mpText(exact.p.x)},
                    {"py", mpText(exact.p.y)},
                    {"pz", mpText(exact.p.z)},
                    {"m", "0"},
                    {"origin", "PB_real"},
                    {"owner", std::to_string(j)},
                    {"native_floor", cgcSetting(cfg.Q0)},
                    {"LC_ordering_cap", cgcSetting(V)},
                    {"production_qT", cgcSetting(e.p.pT())},
                    {"native_origin_upper", cgcSetting(e.p.pT())}};
            rows.push_back(row);
            history << j << '\t' << e.trial << '\t' << mpText(exact.xBefore) << '\t'
                    << mpText(exact.xAfter) << '\t' << mpText(exact.z) << '\t' << mpText(exact.mu)
                    << '\t' << mpText(sqrt(exact.p.x * exact.p.x + exact.p.y * exact.p.y)) << '\t'
                    << mpText(exact.p.e) << '\t' << mpText(exact.p.x) << '\t' << mpText(exact.p.y)
                    << '\t' << mpText(exact.p.z) << '\n';
        }
        MPFour total{0, 0, 0, 0};
        MP shell = 0;
        double roundedShell = 0;
        Pythia8::Vec4 rounded;
        std::map<int, int> colours;
        for (auto r : rows) {
            MPFour p{MP(r.at("E")), MP(r.at("px")), MP(r.at("py")), MP(r.at("pz"))};
            total = total + p;
            MP m(r.at("m"));
            if (!(p.e > 0))
                throw std::runtime_error("Nonpositive final MP energy");
            shell = mpMax(shell, mpAbs(mpDot(p, p) - m * m) / mpMax(1, p.e * p.e));
            auto d = cgc8::momentum(r);
            rounded += d;
            double mass = std::stod(r.at("m"));
            roundedShell = std::max(roundedShell, std::abs(d.m2Calc() - mass * mass) /
                                                      std::max(1., d.e() * d.e()));
            if (std::stoi(r.at("col")))
                ++colours[std::stoi(r.at("col"))];
            if (std::stoi(r.at("acol")))
                --colours[std::stoi(r.at("acol"))];
        }
        MP closure = mpMax(mpAbs(total.e - cgcEnergy()),
                           mpMax(mpAbs(total.x), mpMax(mpAbs(total.y), mpAbs(total.z)))) /
                     cgcEnergy();
        double roundedClosure =
            cgc8::maximum(rounded - Pythia8::Vec4(0, 0, 0, cgcEnergy())) / cgcEnergy();
        bool closed = true;
        for (auto c : colours)
            if (c.second)
                closed = false;
        if (!(closure <= MP("1e-12") && shell <= MP("1e-12") && roundedClosure <= 1e-12 &&
              roundedShell <= 1e-12 && closed))
            throw std::runtime_error("Unchanged final physical/colour gates failed");
        cgc8::writeActive(out + "/ACTIVE.tsv", rows);
        std::ofstream traceIndex(out + "/PB_TRACE_INDEX.json");
        traceIndex
            << "{\"retained_native_trace\":" << std::quoted(std::string(argv[6]))
            << ",\"new_proposal_trace\":\"MP_trials.tsv\",\"new_rng_before\":\"MP_rng_before.txt\","
               "\"new_rng_after\":\"MP_rng_after.txt\",\"new_native_generator_calls\":"
            << sampled.calls
            << ",\"native_rng_seek_rechecked\":true,\"new_trace_uses_boundary_coordinates\":true}"
               "\n";
        std::ofstream summary(out + "/summary.tsv");
        summary << std::setprecision(17) << "key\tvalue\nPB_count\t" << chain.emissions.size()
                << "\nPB_trials\t" << chain.trials << "\nmax_accept_weight\t"
                << mpText(sampled.maxWeight) << "\nclosure\t" << mpText(closure) << "\nshell\t"
                << mpText(shell) << "\ncolour_closed\t1\nQA_x\t" << mpText(qx) << "\nQA_y\t"
                << mpText(qy) << "\nlatent_initial_Kx\t" << kx << "\nlatent_initial_Ky\t" << ky
                << "\nlatent_PB_parent_Kx\t" << kx + qx.convert_to<double>()
                << "\nlatent_PB_parent_Ky\t" << ky + qy.convert_to<double>() << "\nPB_ancestor_x\t"
                << chain.xEnd << "\nphysical_hard_px\t" << mpText(budget.X0 - qx)
                << "\nphysical_hard_py\t" << mpText(budget.Y0 - qy)
                << "\nnew_target_primordial_draws\t0\nmatching_rebuilt\t0\nMP_boundary_proposals\t"
                << sampled.proposals << "\nMP_physical_vetoes\t" << sampled.physicalVeto
                << "\nMP_thinning_vetoes\t" << sampled.thinningVeto << "\nrounded_closure\t"
                << roundedClosure << "\nrounded_shell\t" << roundedShell
                << "\nfuture_PB_support_certified_empty\t1\n";
        return 0;
    } catch (const BoundaryProposalUnavailable &e) {
        std::cerr << "PB_BOUNDARY_NOT_APPLICABLE " << e.what() << '\n';
        return 3;
    } catch (const std::exception &e) {
        std::cerr << "MP_BOUNDARY_FAILURE " << e.what() << '\n';
        return 2;
    }
}
