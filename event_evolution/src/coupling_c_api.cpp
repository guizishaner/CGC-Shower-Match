// Provide a checked C ABI to the installed PYTHIA AlphaStrong for Python callers.
#include <iomanip>
#include <sstream>
#include "shared_coupling.hpp"
#include <limits>
extern "C" {
void *gbw_alpha_create_capped(double value, int order, int nfmax, int cmw, double maximum) {
    try {
        return new SharedCoupling(value, order, nfmax, cmw != 0, maximum);
    } catch (...) {
        return nullptr;
    }
}
void gbw_alpha_destroy(void *handle) {
    delete static_cast<SharedCoupling *>(handle);
}
double gbw_alpha_evaluate(void *handle, double q2) {
    try {
        if (!handle)
            throw std::runtime_error("Null coupling handle");
        return (*static_cast<SharedCoupling *>(handle))(q2);
    } catch (...) {
        return std::numeric_limits<double>::quiet_NaN();
    }
}
int gbw_alpha_knots(void *handle, double *out, int size) {
    try {
        auto v = static_cast<SharedCoupling *>(handle)->knots();
        if (size < int(v.size()))
            return -1;
        for (unsigned i = 0; i < v.size(); ++i)
            out[i] = v[i];
        return int(v.size());
    } catch (...) {
        return -1;
    }
}
}
