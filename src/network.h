#pragma once
#include <vector>
#include <cmath>
#include "utils.h"

struct MLP {
    int in_dim, hidden_dim, out_dim;
    std::vector<std::vector<double>> W1, W2;
    std::vector<double> b1, b2;
    std::vector<std::vector<double>> vW1, vW2;
    std::vector<double> vb1, vb2;
    RNG rng;

    MLP(int in_dim, int hidden_dim, int out_dim, unsigned seed=42)
        : in_dim(in_dim), hidden_dim(hidden_dim), out_dim(out_dim), rng(seed) {
        init_params();
    }

    void init_params() {
        auto xavier = [&](int fan_in, int fan_out) {
            return std::sqrt(6.0 / (fan_in + fan_out));
        };
        double lim1 = xavier(in_dim, hidden_dim);
        double lim2 = xavier(hidden_dim, out_dim);

        W1.assign(hidden_dim, std::vector<double>(in_dim));
        for (int i=0;i<hidden_dim;i++)
            for (int j=0;j<in_dim;j++)
                W1[i][j] = rng.uniform(-lim1, lim1);
        b1.assign(hidden_dim, 0.0);

        W2.assign(out_dim, std::vector<double>(hidden_dim));
        for (int i=0;i<out_dim;i++)
            for (int j=0;j<hidden_dim;j++)
                W2[i][j] = rng.uniform(-lim2, lim2);
        b2.assign(out_dim, 0.0);

        vW1.assign(hidden_dim, std::vector<double>(in_dim, 0.0));
        vW2.assign(out_dim, std::vector<double>(hidden_dim, 0.0));
        vb1.assign(hidden_dim, 0.0);
        vb2.assign(out_dim, 0.0);
    }

    struct Cache {
        std::vector<double> x, z1, a1, z2, p;
    };

    Cache forward(const std::vector<double>& x) const {
        Cache c; c.x = x;
        c.z1.assign(hidden_dim, 0.0);
        for (int i=0;i<hidden_dim;i++) {
            double s = b1[i];
            for (int j=0;j<in_dim;j++) s += W1[i][j] * x[j];
            c.z1[i] = s;
        }
        c.a1.resize(hidden_dim);
        for (int i=0;i<hidden_dim;i++) c.a1[i] = relu(c.z1[i]);

        c.z2.assign(out_dim, 0.0);
        for (int i=0;i<out_dim;i++) {
            double s = b2[i];
            for (int j=0;j<hidden_dim;j++) s += W2[i][j] * c.a1[j];
            c.z2[i] = s;
        }
        c.p = c.z2;
        softmax(c.p);
        return c;
    }

    struct Grads {
        std::vector<std::vector<double>> dW1, dW2;
        std::vector<double> db1, db2;
    };

    Grads backward(const Cache& c, const std::vector<double>& yhot) const {
        std::vector<double> dz2(out_dim);
        for (int i=0;i<out_dim;i++) dz2[i] = c.p[i] - yhot[i];

        std::vector<std::vector<double>> dW2(out_dim, std::vector<double>(hidden_dim, 0.0));
        std::vector<double> db2(out_dim, 0.0);
        for (int i=0;i<out_dim;i++) {
            db2[i] += dz2[i];
            for (int j=0;j<hidden_dim;j++) dW2[i][j] += dz2[i] * c.a1[j];
        }

        std::vector<double> dz1(hidden_dim, 0.0);
        for (int j=0;j<hidden_dim;j++) {
            double s = 0.0;
            for (int i=0;i<out_dim;i++) s += W2[i][j] * dz2[i];
            dz1[j] = s * relu_grad(c.z1[j]);
        }

        std::vector<std::vector<double>> dW1(hidden_dim, std::vector<double>(in_dim, 0.0));
        std::vector<double> db1(hidden_dim, 0.0);
        for (int i=0;i<hidden_dim;i++) {
            db1[i] += dz1[i];
            for (int j=0;j<in_dim;j++) dW1[i][j] += dz1[i] * c.x[j];
        }

        return {dW1, dW2, db1, db2};
    }

    void sgd_momentum_step(const Grads& g, double lr, double momentum, int batch_size) {
        double scale = 1.0 / batch_size;
        for (int i=0;i<hidden_dim;i++) {
            for (int j=0;j<in_dim;j++) {
                vW1[i][j] = momentum*vW1[i][j] - lr * g.dW1[i][j]*scale;
                W1[i][j] += vW1[i][j];
            }
            vb1[i] = momentum*vb1[i] - lr * g.db1[i]*scale;
            b1[i] += vb1[i];
        }
        for (int i=0;i<out_dim;i++) {
            for (int j=0;j<hidden_dim;j++) {
                vW2[i][j] = momentum*vW2[i][j] - lr * g.dW2[i][j]*scale;
                W2[i][j] += vW2[i][j];
            }
            vb2[i] = momentum*vb2[i] - lr * g.db2[i]*scale;
            b2[i] += vb2[i];
        }
    }
};
