#include "quantcuda/core.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace qc {
double infer_one(const Network& net, const Feature& x) {
    double out = net.b2;
    for (int h = 0; h < hidden; ++h) {
        double z = net.b1[h];
        for (int j = 0; j < features; ++j) z += net.w1[h * features + j] * x[j];
        out += net.w2[h] * std::tanh(z);
    }
    return out;
}

Network fit_network(const std::vector<Feature>& x, const std::vector<double>& y,
                    std::uint64_t seed, int epochs) {
    if (x.empty() || x.size() != y.size() || epochs < 1) throw std::runtime_error("invalid training shape");
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0, 0.2);
    Network net;
    for (auto& w : net.w1) w = normal(rng);
    for (auto& w : net.w2) w = normal(rng) * 0.25;
    // Full-batch gradient descent: deterministic CPU reference, no ML dependencies.
    // Labels are volatility-normalized returns. Fixed epochs avoid test-set selection.
    for (int epoch = 0; epoch < epochs; ++epoch) {
        Network grad;
        for (std::size_t i = 0; i < x.size(); ++i) {
            double a[hidden], prediction = net.b2;
            for (int h = 0; h < hidden; ++h) {
                double z = net.b1[h];
                for (int j = 0; j < features; ++j) z += net.w1[h*features+j] * x[i][j];
                a[h] = std::tanh(z);
                prediction += net.w2[h] * a[h];
            }
            const double error = 2.0 * (prediction - y[i]) / x.size();
            grad.b2 += error;
            for (int h = 0; h < hidden; ++h) {
                grad.w2[h] += error * a[h];
                const double dz = error * net.w2[h] * (1.0 - a[h]*a[h]);
                grad.b1[h] += dz;
                for (int j = 0; j < features; ++j) grad.w1[h*features+j] += dz*x[i][j];
            }
        }
        const double lr = 0.03 / (1.0 + 0.01 * epoch), l2 = 0.002;
        for (int j = 0; j < hidden*features; ++j) net.w1[j] -= lr*(grad.w1[j]+l2*net.w1[j]);
        for (int h = 0; h < hidden; ++h) {
            net.b1[h] -= lr*grad.b1[h];
            net.w2[h] -= lr*(grad.w2[h]+l2*net.w2[h]);
        }
        net.b2 -= lr*grad.b2;
    }
    return net;
}

std::array<double, features + 1> fit_ridge(const std::vector<Feature>& x,
                                        const std::vector<double>& y, double penalty) {
    if (x.empty() || x.size() != y.size() || penalty <= 0) throw std::runtime_error("invalid ridge inputs");
    constexpr int n = features + 1;
    double a[n][n+1]{};
    for (std::size_t i = 0; i < x.size(); ++i) {
        double row[n]; row[0] = 1;
        for (int j = 0; j < features; ++j) row[j+1] = x[i][j];
        for (int j = 0; j < n; ++j) {
            a[j][n] += row[j]*y[i];
            for (int k = 0; k < n; ++k) a[j][k] += row[j]*row[k];
        }
    }
    for (int j = 1; j < n; ++j) a[j][j] += penalty;
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        for (int j = k+1; j < n; ++j) if (std::abs(a[j][k]) > std::abs(a[pivot][k])) pivot = j;
        for (int j = 0; j <= n; ++j) std::swap(a[k][j], a[pivot][j]);
        if (std::abs(a[k][k]) < 1e-12) throw std::runtime_error("singular ridge system");
        const double divisor = a[k][k];
        for (int j = k; j <= n; ++j) a[k][j] /= divisor;
        for (int i = 0; i < n; ++i) if (i != k) {
            const double factor = a[i][k];
            for (int j = k; j <= n; ++j) a[i][j] -= factor*a[k][j];
        }
    }
    std::array<double,n> result{};
    for (int j = 0; j < n; ++j) result[j] = a[j][n];
    return result;
}
} // namespace qc
