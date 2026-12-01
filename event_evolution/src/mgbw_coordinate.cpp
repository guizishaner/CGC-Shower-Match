// CPU quadrature for the locally subtracted MGBW coordinate kernel.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

using std::exp;
using std::expm1;
using std::fabs;
#include "mgbw_coordinate_kernel.hpp"

namespace {
constexpr double pi = 3.141592653589793238462643383279502884;
constexpr int max_edges = 512;

struct Gamma {
    const double* nodes;
    const double* coefficients;
    int cells;
    double inverse_step;

    double operator()(double radius) const {
        if (radius == 0.0) {
            return 0.0;
        }
        const double z = std::log(radius);
        if (z < nodes[0]) {
            return 0.5 * radius * radius * (std::log(2.0) - z - 0.07721566490153286);
        }
        if (z > nodes[cells]) {
            return radius - 0.5 * std::log(1.5707963267948966 * radius)
                - std::log1p((0.375 + (-0.1171875 + 0.1025390625 / radius) / radius) / radius);
        }
        const int i = std::min(cells - 1, std::max(0, int((z - nodes[0]) * inverse_step)));
        const double x = z - nodes[i];
        const double* c = coefficients + 4 * i;
        return ((c[0] * x + c[1]) * x + c[2]) * x + c[3];
    }
};

struct Rule {
    const double* nodes;
    const double* weights;
    int count;
};

struct Sum {
    double value = 0.0;
    double correction = 0.0;

    void add(double x) {
        const double adjusted = x - correction;
        const double next = value + adjusted;
        correction = (next - value) - adjusted;
        value = next;
    }
};

double positive_mod(double value) {
    const double result = std::fmod(value, 2.0 * pi);
    return result < 0.0 ? result + 2.0 * pi : result;
}

bool insert_edge(std::array<double, max_edges>& edges, int& count, double value) {
    if (value <= -pi + 1e-14 || value >= pi - 1e-14) {
        return true;
    }
    if (count == max_edges) {
        return false;
    }
    edges[count++] = value;
    return true;
}

bool feature_edges(double rho, double radius, double offset,
                   std::array<double, max_edges>& edges, int& count) {
    if (radius == 0.0) {
        return true;
    }
    const double h = std::min(pi / 64.0, std::abs(rho - radius) / std::sqrt(rho * radius));
    if (!(h > 0.0)) {
        return false;
    }
    for (int shift = -1; shift <= 1; ++shift) {
        const double translated = shift * (2.0 * pi);
        if (!insert_edge(edges, count, offset + translated)) {
            return false;
        }
        double gap = h;
        for (int j = 0; j < 127; ++j) {
            if (!insert_edge(edges, count, (-gap + offset) + translated)
                || !insert_edge(edges, count, (gap + offset) + translated)) {
                return false;
            }
            if (gap == pi) {
                break;
            }
            gap = std::min(pi, 4.0 * gap);
        }
        if (gap != pi) {
            return false;
        }
    }
    return true;
}

double smooth_q(double gw, double gr, double gu, double gup, double gb, double gc,
                double rho_squared, double split_squared, double c4) {
    const double n = gw + gr - gb - gc;
    const double d = gw + gr - gu - gup;
    const double denominator = rho_squared + split_squared;
    if (d < -2.0) {
        const double difference = gu + gup - gb - gc;
        return c4 * (difference / d - (n / d) * exp(d) + split_squared / denominator);
    }
    return note_q_value(gw, gr, gu, gup, gb, gc, true, true) - c4 * (rho_squared / denominator);
}

double integrate(double w, double r, double theta, const Rule& radial, const Rule& angular,
                 const Gamma& gamma, double split_scale, std::uint64_t& terms) {
    const double rx = r * std::cos(theta);
    const double ry = r * std::sin(theta);
    const double dx = w - rx;
    const double dy = -ry;
    const double d = std::hypot(dx, dy);
    const double center = std::atan2(ry, rx - w);
    const std::array<double, 3> radii = {d, r, w};
    const std::array<double, 3> features = {center, theta, pi};
    std::array<double, 3> offsets{};
    for (int i = 0; i < 3; ++i) {
        offsets[i] = positive_mod((features[i] - center) + pi) - pi;
    }
    std::array<double, 5> raw = {0.0, w / (1.0 + w), r / (1.0 + r), d / (1.0 + d), 1.0};
    std::sort(raw.begin(), raw.end());
    std::array<double, 5> limits{};
    int n_limits = 1;
    for (int i = 1; i < 4; ++i) {
        if (raw[i] - raw[i - 1] > 4e-15 && 1.0 - raw[i] > 4e-15) {
            limits[n_limits++] = raw[i];
        }
    }
    limits[n_limits++] = 1.0;

    const double gw = gamma(w);
    const double gr = gamma(r);
    const double c4 = exp(-gw - 2.0 * gr);
    const double split_squared = split_scale * split_scale;
    Sum total;
    std::array<double, max_edges> edges;
    for (int panel = 0; panel < n_limits - 1; ++panel) {
        const double a = limits[panel];
        const double b = limits[panel + 1];
        const double half = (b - a) / 2.0;
        for (int j = 0; j < radial.count; ++j) {
            const double x = (a + b) / 2.0 + half * radial.nodes[j];
            const double y = 1.0 - x;
            const double rho = x / y;
            const double weight = half * radial.weights[j] * x / (y * y * y);
            if (!(rho > 0.0 && weight > 0.0 && std::isfinite(weight))) {
                return std::numeric_limits<double>::quiet_NaN();
            }
            int n_angles = 3;
            edges[0] = -pi;
            edges[1] = 0.0;
            edges[2] = pi;
            for (int i = 0; i < 3; ++i) {
                if (!feature_edges(rho, radii[i], offsets[i], edges, n_angles)) {
                    return std::numeric_limits<double>::quiet_NaN();
                }
            }
            auto end = edges.begin() + n_angles;
            std::sort(edges.begin(), end);
            n_angles = int(std::unique(edges.begin(), end) - edges.begin());
            terms += std::uint64_t(n_angles - 1) * angular.count;
            const double gup = gamma(rho);
            const double rho_squared = rho * rho;
            Sum row;
            for (int i = 0; i < n_angles - 1; ++i) {
                const double ah = (edges[i + 1] - edges[i]) / 2.0;
                const double mid = (edges[i + 1] + edges[i]) / 2.0;
                for (int k = 0; k < angular.count; ++k) {
                    const double psi = positive_mod(center + (mid + ah * angular.nodes[k]));
                    const double x_u = rho * std::cos(psi);
                    const double y_u = rho * std::sin(psi);
                    const double u_x = x_u + dx;
                    const double u_y = y_u + dy;
                    const double u_squared = u_x * u_x + u_y * u_y;
                    const double numerator = u_x * x_u + u_y * y_u;
                    const double gu = gamma(std::sqrt(u_squared));
                    const double gb = gamma(std::hypot(rx + u_x, ry + u_y));
                    const double gc = gamma(std::hypot(rx - x_u, ry - y_u));
                    const double q = smooth_q(gw, gr, gu, gup, gb, gc, rho_squared, split_squared, c4);
                    const double kernel = numerator / (u_squared * rho_squared);
                    row.add((ah * angular.weights[k]) * kernel * q);
                }
            }
            total.add(weight * row.value);
        }
    }
    return total.value;
}
}  // namespace

extern "C" int evaluate_coordinate(const double* geometry, int count,
                                    const double* radial_nodes, const double* radial_weights, int n_radial,
                                    const double* angle_nodes, const double* angle_weights, int n_angle,
                                    const double* nodes, const double* coefficients, int cells, double inverse,
                                    double split_scale, double* values, std::uint64_t* terms) {
    const Gamma gamma = {nodes, coefficients, cells, inverse};
    const Rule radial = {radial_nodes, radial_weights, n_radial};
    const Rule angle = {angle_nodes, angle_weights, n_angle};
    for (int i = 0; i < count; ++i) {
        const double* g = geometry + 3 * i;
        terms[i] = 0;
        values[i] = integrate(g[0], g[1], g[2], radial, angle, gamma, split_scale, terms[i]);
        if (!std::isfinite(values[i])) {
            return i + 1;
        }
    }
    return 0;
}
