// Apply primordial transverse momentum, close colour strings and run Lund fragmentation.
#include "runtime_parameters.hpp"
// Native P8 Gaussian stream and native Lund/decays with an explicit CGC ledger.
#include "io.hpp"
#include "kinematics.hpp"
#include "fsr_roundoff.hpp"
#include <memory>
#include <limits>
#include <sstream>
using namespace Pythia8;
using cgc8::Row;
namespace {
constexpr double lundTolerance = 1e-12;
constexpr int recordPrecision = 17;

struct LundResiduals {
    double closure;
    double shell;
};

LundResiduals lundResiduals(const Event &event, const std::vector<int> &finals,
                            const Vec4 &reference) {
    Vec4 total;
    double shell = 0;
    for (int i : finals) {
        const auto &q = event[i];
        total += q.p();
        const double residual = std::abs(q.p().m2Calc() - q.m() * q.m()) /
                                std::max(1., q.e() * q.e());
        if (!std::isfinite(residual) || !(q.e() > 0) || !(q.m() >= 0))
            return {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
        shell = std::max(shell, residual);
    }
    return {cgc8::maximum(total - reference) / std::max(1., reference.e()), shell};
}

long double recordedValue(double value) {
    std::ostringstream text;
    text << std::setprecision(recordPrecision) << value;
    return std::stold(text.str());
}

bool passesLundGate(const LundResiduals &residuals, const Event &event,
                    const std::vector<int> &finals) {
    if (!(residuals.closure <= lundTolerance && residuals.shell <= lundTolerance))
        return false;
    constexpr double binaryGuard = 32 * std::numeric_limits<double>::epsilon();
    if (residuals.shell <= lundTolerance - binaryGuard)
        return true;

    // A double-precision shell check close to the cut can disagree with the
    // Python audit of the decimal TSV. Check the values that record() writes.
    constexpr long double recordGuard = 32 * std::numeric_limits<long double>::epsilon();
    for (int i : finals) {
        const auto &q = event[i];
        const long double e = recordedValue(q.e()), x = recordedValue(q.px()),
                          y = recordedValue(q.py()), z = recordedValue(q.pz()),
                          m = recordedValue(q.m());
        const long double residual = std::abs((e - z) * (e + z) - x * x - y * y - m * m) /
                                     std::max(1.L, e * e);
        if (!(residual <= 1e-12L - recordGuard))
            return false;
    }
    return true;
}
} // namespace

double dominant(const Vec4 &p, double m, int sign) {
    long double mt = (long double)m * m + (long double)p.px() * p.px() +
                     (long double)p.py() * p.py(),
                z = p.pz(), E = std::sqrt(mt + z * z);
    return double(sign * z >= 0 ? E + sign * z : mt / (E - sign * z));
}
void record(Pythia &p, const std::string &path) {
    std::ofstream f(path);
    f << std::setprecision(recordPrecision)
      << "index\tpdg\tstatus\tm1\tm2\td1\td2\tcol\tacol\tE\tpx\tpy\tpz\tm\tcharge3\tbaryon3\thadron"
         "\tparton\tfinal\tmothers\n";
    for (int i = 0; i < p.event.size(); ++i) {
        auto &q = p.event[i];
        f << i << '\t' << q.id() << '\t' << q.status() << '\t' << q.mother1() << '\t' << q.mother2()
          << '\t' << q.daughter1() << '\t' << q.daughter2() << '\t' << q.col() << '\t' << q.acol()
          << '\t' << q.e() << '\t' << q.px() << '\t' << q.py() << '\t' << q.pz() << '\t' << q.m()
          << '\t' << p.particleData.chargeType(q.id()) << '\t'
          << p.particleData.baryonNumberType(q.id()) << '\t' << q.isHadron() << '\t' << q.isParton()
          << '\t' << q.isFinal() << '\t';
        bool first = true;
        for (int m : q.motherList()) {
            if (!first)
                f << ',';
            f << m;
            first = false;
        }
        f << '\n';
    }
}
std::vector<int> observable(Pythia &p) {
    // A roundoff repair must preserve the spectrum bins and analysis cuts.
    static constexpr std::array<double, 10> ptEdges{
        1., 1.25, 1.5, 1.75, 2., 2.5, 3., 4., 5., 6.};
    std::vector<std::pair<int, double>> triggers, associates;
    constexpr size_t ptOffset = 26; // trigger, associate and 24 angular bins
    // Also compare single-particle underflow and overflow when correcting the subsystem.
    std::vector<int> out(ptOffset + ptEdges.size() + 1);
    const double pi = std::acos(-1.);
    for (int i = 1; i < p.event.size(); ++i) {
        auto &q = p.event[i];
        if (!q.isFinal() || !q.isHadron() || !p.particleData.chargeType(q.id()))
            continue;
        double pt = std::hypot(q.px(), q.py());
        if (pt == 0)
            continue;
        double eta = std::asinh(q.pz() / pt), phi = std::atan2(q.py(), q.px());
        if (!(parameters().number("eta_min") < eta && eta < parameters().number("eta_max")))
            continue;
        auto high = std::upper_bound(ptEdges.begin(), ptEdges.end(), pt);
        ++out[ptOffset + static_cast<size_t>(high - ptEdges.begin())];
        if (parameters().number("trigger_pt_min") <= pt &&
            pt < parameters().number("trigger_pt_max"))
            triggers.push_back({i, phi});
        if (parameters().number("associate_pt_min") < pt &&
            pt < parameters().number("associate_pt_max"))
            associates.push_back({i, phi});
    }
    out[0] = triggers.size();
    out[1] = associates.size();
    for (auto t : triggers)
        for (auto a : associates) {
            if (t.first == a.first)
                continue;
            // Use the same positive modulo and first edge as the Python reducer.
            const double start = -97.5 * (pi / 180.);
            double phi = std::fmod(a.second - t.second - start, 2 * pi);
            if (phi < 0.)
                phi += 2 * pi;
            ++out[2 + int(phi / (pi / 12)) % 24];
        }
    return out;
}
int main(int argc, char **argv) {
    try {
        if (argc != 7)
            throw std::runtime_error("active card output seed xmldoc primordial-fake|fragment-fake");
        std::string out = argv[3], mode = argv[6];
        auto input = cgc8::readTable(argv[1]);
        unsigned seed = 1 + std::stoul(argv[4]) % 900000000;
        if (mode == "primordial-fake") {
            Rndm rndm;
            rndm.init(seed);
            rndm.dumpState(out + "/rng_before.bin");
            auto rows = input;
            double kx = 0, ky = 0;
            int attempts = 0;
            std::vector<int> group, other, ai, bi;
            std::vector<cgc8::Leg> legs;
            std::vector<cgc8::BeamBudgetLeg> A, B;
            double ax = 0, ay = 0;
            for (int i = 0; i < int(input.size()); ++i) {
                auto &r = input[i];
                auto p = cgc8::momentum(r);
                auto role = r.at("origin");
                if (role == "remnant_projectile") {
                    ai.push_back(i);
                    ax += p.px();
                    ay += p.py();
                } else if (role == "remnant_target")
                    bi.push_back(i);
                else if (role == "PB_real" || role == "fake_budget")
                    other.push_back(
                        i); // No independent target Gaussian or kick of PB real legs.
                else {
                    group.push_back(i);
                    legs.push_back({p, std::stod(r.at("m"))});
                }
            }
            if (group.empty() || ai.empty() || bi.empty())
                throw std::runtime_error("Primordial physical subsystem missing");
            auto shape = [&](const std::vector<int> &ids, int sign,
                             std::vector<cgc8::BeamBudgetLeg> &v) {
                long double large = 0, x = 0, y = 0;
                for (int i : ids) {
                    auto p = cgc8::momentum(input[i]);
                    large += dominant(p, std::stod(input[i].at("m")), sign);
                    x += p.px();
                    y += p.py();
                }
                for (int i : ids) {
                    auto &r = input[i];
                    auto p = cgc8::momentum(r);
                    v.push_back({std::stoi(r.at("pdg")), std::stoi(r.at("col")),
                                 std::stoi(r.at("acol")), std::stod(r.at("m")),
                                 double(dominant(p, std::stod(r.at("m")), sign) / large),
                                 double(p.px() - x / ids.size()),
                                 double(p.py() - y / ids.size()), p});
                }
            };
            shape(ai, 1, A);
            shape(bi, -1, B);
            bool ok = false;
            std::ofstream trials(out + "/primordial_trials.tsv");
            trials << std::setprecision(17) << "attempt\tkx\tky\taccepted\n";
            for (int j = 0; j < parameters().integer("primordial_attempt_limit"); ++j) {
                ++attempts;
                auto g = rndm.gauss2();
                double x = parameters().number("primordial_sigma") * g.first,
                       y = parameters().number("primordial_sigma") * g.second;
                auto moved = cgc8::recoil(legs, x, y);
                Vec4 real = cgc8::total(moved);
                for (int i : other)
                    real += cgc8::momentum(input[i]);
                auto a = A, b = B;
                bool good = cgc8::closeBeamBudget(a, b, Vec4(0, 0, 0, cgcEnergy()) - real, ax - x,
                                                ay - y);
                trials << j << '\t' << x << '\t' << y << '\t' << good << '\n';
                if (!good)
                    continue;
                for (size_t k = 0; k < group.size(); ++k)
                    cgc8::setMomentum(rows[group[k]], moved[k].p);
                for (size_t k = 0; k < ai.size(); ++k)
                    cgc8::setMomentum(rows[ai[k]], a[k].p);
                for (size_t k = 0; k < bi.size(); ++k)
                    cgc8::setMomentum(rows[bi[k]], b[k].p);
                kx = x;
                ky = y;
                ok = true;
                break;
            }
            if (!ok)
                throw std::runtime_error(
                    "Primordial conditional physical support budget exhausted; UNKNOWN");
            rndm.dumpState(out + "/rng_after.bin");
            cgc8::writeActive(out + "/ACTIVE.tsv", rows);
            Vec4 total;
            double shell = 0;
            for (auto &r : rows) {
                auto p = cgc8::momentum(r);
                total += p;
                shell = std::max(shell, std::abs(p.m2Calc() - std::pow(std::stod(r.at("m")), 2)) /
                                            std::max(1., p.e() * p.e()));
            }
            double closure = cgc8::maximum(total - Vec4(0, 0, 0, cgcEnergy())) / cgcEnergy();
            std::ofstream s(out + "/summary.tsv");
            s << std::setprecision(17) << "key\tvalue\nclosure\t" << closure << "\nshell\t" << shell
              << "\nkick_x\t" << kx << "\nkick_y\t" << ky << "\nGaussian_sigma_each_component\t"
              << parameters().number("primordial_sigma") << "\nprojectile_draw_attempts\t"
              << attempts << "\ntarget_draws\t0\nPB_real_legs_kicked\t0\n";
            s.flush();
            if (closure > 1e-12 || shell > 1e-12)
                throw std::runtime_error("Primordial original physical gates");
            return 0;
        }
        if (mode != "fragment-fake")
            throw std::runtime_error("Explicit endstage mode required");
        Pythia p(argv[5], false);
        if (!p.readFile(argv[2]))
            throw std::runtime_error("Frozen fragmentation card refused");
        for (auto s :
             {"ProcessLevel:all = off", "PartonLevel:all = off", "HadronLevel:all = on",
              "ColourReconnection:reconnect = off", "ColourReconnection:forceHadronLevelCR = off",
              "BeamRemnants:primordialKT = off", "Init:showChangedSettings = off",
              "Init:showChangedParticleData = off"})
            if (!p.readString(s))
                throw std::runtime_error("Native fragment setting refused");
        if (!p.init())
            throw std::runtime_error("Native Lund initialization");
        p.rndm.init(seed);
        p.rndm.dumpState(out + "/rng_before.bin");
        p.event.reset();
        Vec4 reference;
        int reserve = 0, charge = 0, baryon = 0;
        std::ofstream roots(out + "/input_roots.tsv");
        roots << "native_index\tinput_index\tpdg\torigin\n";
        for (size_t k = 0; k < input.size(); ++k) {
            auto &r = input[k];
            auto q = cgc8::momentum(r);
            reference += q;
            int id = std::stoi(r.at("pdg")), c = std::stoi(r.at("col")),
                a = std::stoi(r.at("acol"));
            reserve = std::max({reserve, c, a});
            int i = p.event.append(id, 23, c, a, q, std::stod(r.at("m")));
            charge += p.particleData.chargeType(id);
            baryon += p.particleData.baryonNumberType(id);
            roots << i << '\t' << k << '\t' << id << '\t' << r.at("origin") << '\n';
        }
        if ((input.empty() || !std::isfinite(reference.e()) || reference.e() <= 0. ||
             !std::isfinite(reference.px()) || !std::isfinite(reference.py()) ||
             !std::isfinite(reference.pz()))) {
            throw std::runtime_error("Invalid fake-subsystem reference momentum");
        }
        const double closureScale = std::max(1., reference.e());
        p.event[0].p(reference);
        p.event[0].m(reference.mCalc());
        p.event.initColTag(reserve);
        record(p, out + "/before.tsv");
        Event originalPartons = p.event;
        double rawClosure = 0, rawShell = 0, correction = 0;
        LundResiduals candidate{};
        bool rawPass = false, done = false;
        int attempts = 0;
        std::ofstream retryLog(out + "/native_retry.tsv");
        retryLog << "attempt\taccepted\treason\n";
        for (int attempt = 0; attempt < 8; ++attempt) {
            attempts = attempt + 1;
            if (attempt)
                p.event = originalPartons;
            bool ok = p.forceHadronLevel();
            Event nativeOutput = p.event;
            record(p, out + "/full_event.tsv");
            p.rndm.dumpState(out + "/rng_after.bin");
            std::vector<int> finals;
            for (int i = 1; i < p.event.size(); ++i)
                if (p.event[i].isFinal())
                    finals.push_back(i);
            candidate = lundResiduals(p.event, finals, reference);
            rawClosure = candidate.closure;
            rawShell = candidate.shell;
            correction = 0;
            rawPass = ok && passesLundGate(candidate, p.event, finals);
            std::string rejected = ok ? "" : "Native Lund/MiniString returned failure";
            if (ok && !rawPass) {
                record(p, out + "/full_event_RAW.tsv");
                auto counts = observable(p);
                try {
                    correction = cgc8::projectRoundoff(
                        p.event, finals,
                        {reference.e(), reference.px(), reference.py(), reference.pz()},
                        finals.size());
                } catch (const std::runtime_error &failure) {
                    const std::string reason = failure.what();
                    if (reason != "Native FSR mismatch exceeds numerical projection support" &&
                        reason != "Native FSR roundoff correction exceeds declared support" &&
                        reason != "Degenerate native FSR projection" &&
                        reason != "Native FSR roundoff projection did not converge")
                        throw;
                    rejected = reason;
                }
                if (rejected.empty()) {
                    candidate = lundResiduals(p.event, finals, reference);
                    if (!passesLundGate(candidate, p.event, finals))
                        rejected = "Projected Lund output fails final numerical gates";
                }
                if (rejected.empty()) {
                    if (observable(p) != counts)
                        throw std::runtime_error(
                            "Roundoff projection changes cuts or a CP bin; UNKNOWN");
                    record(p, out + "/full_event.tsv");
                }
            }
            if (rejected.empty()) {
                retryLog << attempt << "\t1\tACCEPT\n";
                done = true;
                break;
            }
            // Restore the identical parton event but CONTINUE the native RNG stream.
            // Only an invalid native output is rejected. There is no test on cuts.
            p.event = nativeOutput;
            record(p, out + "/NATIVE_REJECTED_" + std::to_string(attempt) + ".tsv");
            p.rndm.dumpState(out + "/rng_after_rejected_" + std::to_string(attempt) + ".bin");
            retryLog << attempt << "\t0\t" << rejected << '\n';
            retryLog.flush();
        }
        if (!done)
            throw std::runtime_error(
                "Native hadronization numerical retry budget exhausted; UNKNOWN");

        const auto [closure, shell] = candidate;
        int cq = 0, cb = 0, n = 0;
        for (int i = 1; i < p.event.size(); ++i) {
            auto &q = p.event[i];
            if (!q.isFinal())
                continue;
            ++n;
            cq += p.particleData.chargeType(q.id());
            cb += p.particleData.baryonNumberType(q.id());
            if (q.isParton() || q.col() || q.acol())
                throw std::runtime_error("Native Lund retained final partons");
        }
        std::ofstream s(out + "/summary.tsv");
        s << std::setprecision(17) << "key\tvalue\nclosure\t" << closure << "\nshell\t" << shell
          << "\ncharge3\t" << cq << "\nbaryon3\t" << cb << "\nfinal_count\t" << n
          << "\ncustom_fragment_fallback\t0\nCR\t0\nraw_closure\t" << rawClosure << "\nraw_shell\t"
          << rawShell << "\nraw_gate_passed\t" << rawPass << "\nroundoff_max_GeV\t" << correction
          << "\ncut_and_CP_bin_identity\t1\n";
        s << "input_charge3\t" << charge << "\ninput_baryon3\t" << baryon
              << "\ninput_energy_GeV\t" << reference.e() << "\nclosure_scale_GeV\t" << closureScale
              << "\nsingle_pt_bin_identity\t1\n";
        s.flush();
        if (attempts > 1)
            s << "native_numerical_retries\t" << attempts - 1 << "\n";
        s.flush();
        // The isolated colour-singlet subsystem carries the quantum numbers of its input.
        if (!std::isfinite(closure) || !std::isfinite(shell) ||
            closure > 1e-12 || shell > 1e-12 ||
            cq != charge || cb != baryon)
            throw std::runtime_error("Native final original conservation/shell/quantum gates");
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "ENDSTAGE_FAILURE " << e.what() << '\n';
        return 2;
    }
}
