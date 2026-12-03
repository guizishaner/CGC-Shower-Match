// Batched Hankel projection of the finite MGBW four-point coordinate integral.
#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr int max_modes = 325;
constexpr int profiles = 4;  // central, d spacing, r spacing, exterior support
constexpr int cuts[] = {72, 180, 252, 288, 312, 324};
constexpr int fields = 15;

int active_modes(int available, double argument) {
    if (argument == 0.) return 0;
    return static_cast<int>(std::min<double>(
        available, std::ceil(argument + 36. + 8. * std::cbrt(argument))));
}

void bessel_sequence(double z, int cap, double* out) {
    if (z < 1.) {
        const double t = -0.25 * z * z;
        double leading = 1.;
        for (int m = 0; m <= cap; ++m) {
            double term = 1., sum = 1.;
            for (int j = 1; j <= 20; ++j) {
                term *= t / (j * (m + j));
                sum += term;
                if (std::abs(term) < 1e-17) break;
            }
            out[m] = leading * sum;
            leading *= (0.5 * z) / (m + 1);
        }
        return;
    }
    const double zero = ::j0(z);
    if (cap == 0) {
        out[0] = zero;
        return;
    }
    const double one = ::j1(z);
    const double scale = 2. / z;
    if (z >= cap) {
        out[0] = zero;
        out[1] = one;
        for (int m = 1; m < cap; ++m) {
            out[m + 1] = (m * scale) * out[m] - out[m - 1];
        }
        return;
    }
    // Use Miller's backward recurrence when forward recurrence is unstable.
    double next = 0., here = 1.;
    for (int m = cap + 60; m > 0; --m) {
        if (std::abs(here) > 1e190) {
            here *= 1e-190;
            next *= 1e-190;
            for (int j = m; j <= cap; ++j) out[j] *= 1e-190;
        }
        const double previous = (m * scale) * here - next;
        if (m - 1 <= cap) out[m - 1] = previous;
        next = here;
        here = previous;
    }
    const double norm = std::abs(zero) >= std::abs(one) ? zero / out[0] : one / out[1];
    for (int m = 0; m <= cap; ++m) out[m] *= norm;
}

double fundamental(double s) {
    const double a = 1. + s;
    return 1. / (pi * a * a);
}

double adjoint(double s) {
    // The short series avoids losing precision in the difference I2-I3.
    if (s < 0.04) {
        return (2. / pi) * (1. / 6. + s * (-1. / 10. + s * (3. / 70.
            + s * (-1. / 63. + s * (5. / 924. + s * (-1. / 572. + s * 7. / 12870.))))));
    }
    const double a = 1. + s / 4.;
    const double i1 = 4. * std::asinh(std::sqrt(s) / 2.) / std::sqrt(s * (s + 4.));
    const double i2 = (1. + i1) / (2. * a);
    const double i3 = (1. + 3. * i2) / (4. * a);
    return (2. / pi) * (i2 - i3) / s;
}
}  // namespace

extern "C" void h_bessel_factors(int count, const double* arguments, int modes, double* output) {
    for (int i = 0; i < count; ++i) {
        double* row = output + static_cast<long>(i) * (modes + 1);
        const int cap = active_modes(modes, arguments[i]);
        bessel_sequence(arguments[i], cap, row);
        std::fill(row + cap + 1, row + modes + 1, 0.);
    }
}

extern "C" void h_project_modes(int count, const double* k, const double* phase,
                                int available, int size, const double* r,
                                const double* radial, double* out) {
    std::array<double, max_modes> bessel{};
    const int stride = available + 1;
    for (int i = 0; i < count; ++i) {
        const int cap = active_modes(available, k[i] * r[size - 1]);
        double terms[max_modes][profiles]{};
        for (int j = 0; j < size; ++j) {
            const double arg = k[i] * r[j];
            const int local = active_modes(cap, arg);
            bessel_sequence(arg, local, bessel.data());
            const double* row = radial + static_cast<long>(j) * stride * profiles;
            for (int m = 0; m <= local; ++m) {
                for (int a = 0; a < profiles; ++a) {
                    terms[m][a] += bessel[m] * row[m * profiles + a];
                }
            }
        }
        std::array<long double, fields> sums{};
        const double* azimuth = phase + static_cast<long>(i) * stride;
        for (int m = 0; m <= cap; ++m) {
            const double projected = azimuth[m] * terms[m][0];
            for (int cut = 0; cut < 6; ++cut) {
                if (m <= cuts[cut]) sums[cut] += projected;
                else if (cut < 5) sums[6 + cut] += std::abs(projected);
            }
            for (int a = 1; a < profiles; ++a) sums[10 + a] += azimuth[m] * terms[m][a];
            if (m > 72 && m <= 252) sums[14] += projected;
        }
        for (int a = 0; a < fields; ++a) out[static_cast<long>(i) * fields + a] = sums[a];
    }
}

extern "C" double h_finite_companion(double p, double qx, double qy, double mu,
                                    int momentum_count, const double* n, const double* radial,
                                    const double* form, int angle_count, const double* cosine,
                                    const double* sine, const double* angular) {
    const double origin = fundamental(p * p) * adjoint(qx * qx + qy * qy);
    long double total = 0.;
    for (int i = 0; i < momentum_count; ++i) {
        double integral = 0.;
        for (int j = 0; j < angle_count; ++j) {
            const double nx = n[i] * cosine[j], ny = n[i] * sine[j];
            const double dx = p + nx;
            const double ux = qx - nx, uy = qy - ny;
            integral += angular[j] * fundamental(dx * dx + ny * ny) * adjoint(ux * ux + uy * uy);
        }
        const double local = form[i] * integral - (n[i] < mu ? origin : 0.);
        total += radial[i] * local;
    }
    return static_cast<double>(total);
}
