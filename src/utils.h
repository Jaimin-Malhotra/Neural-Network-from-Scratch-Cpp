#pragma once
#include <vector>
#include <random>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cassert>

struct RNG {
    std::mt19937 gen;
    explicit RNG(unsigned seed=42) : gen(seed) {}
    double uniform(double a=0.0, double b=1.0) {
        std::uniform_real_distribution<double> d(a,b);
        return d(gen);
    }
};

inline double relu(double x) { return x>0 ? x : 0; }
inline double relu_grad(double x) { return x>0 ? 1.0 : 0.0; }

inline void softmax(std::vector<double>& z) {
    double m = *std::max_element(z.begin(), z.end());
    double sum = 0.0;
    for (double& v : z) { v = std::exp(v - m); sum += v; }
    for (double& v : z) v /= (sum + 1e-12);
}

inline double cross_entropy(const std::vector<double>& p, const std::vector<double>& y) {
    double loss = 0.0;
    for (size_t i=0;i<p.size();++i) loss -= y[i] * std::log(p[i] + 1e-12);
    return loss;
}
