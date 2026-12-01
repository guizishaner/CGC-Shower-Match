// Expose the native first-emission coupling and PDF evaluations to the matching integrals.
#include "shared_coupling.hpp"
#include "Pythia8/Pythia.h"
#include "LHAPDF/LHAPDF.h"
#include <memory>
namespace {
std::unique_ptr<LHAPDF::PDF> pdf;
}
extern "C" int first_configure(const char *path) {
    try {
        parameters().load(path);
        return 0;
    } catch (...) {
        return 1;
    }
}
extern "C" double first_alpha(double q2) {
    return sharedCoupling()(q2);
}
extern "C" double first_lambda3() {
    return sharedCoupling().lambda3();
}
extern "C" double first_freeze_scale2() {
    return sharedCoupling().freezeScale2();
}
extern "C" double first_threshold(int n) {
    return sharedCoupling().threshold(n);
}
extern "C" void first_pdf_init(const char *path) {
    LHAPDF::setVerbosity(0);
    LHAPDF::setPaths(std::vector<std::string>{path});
    pdf.reset(LHAPDF::mkPDF(parameters().text("pdf_set"), parameters().integer("pdf_member")));
}
extern "C" double first_xf(int id, double x, double q2) {
    return pdf && x > 0 && x < 1 && pdf->hasFlavor(id)
               ? pdf->xfxQ2(id, x, std::max(q2, pdf->q2Min()))
               : 0.;
}
extern "C" void first_alpha_array(int n, const double *t, double *out) {
    for (int j = 0; j < n; ++j)
        out[j] = first_alpha(t[j]);
}
extern "C" void first_xf_array(int n, int id, const double *x, double t, double *out) {
    for (int j = 0; j < n; ++j)
        out[j] = first_xf(id, x[j], t);
}
