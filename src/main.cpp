#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>
#include "dataset.h"
#include "network.h"
#include "utils.h"

int main() {
    std::string train_img = "data/emnist-letters-train-images-idx3-ubyte";
    std::string train_lbl = "data/emnist-letters-train-labels-idx1-ubyte";
    std::string test_img  = "data/emnist-letters-test-images-idx3-ubyte";
    std::string test_lbl  = "data/emnist-letters-test-labels-idx1-ubyte";

    Dataset train = Dataset::load_emnist(train_img, train_lbl);
    Dataset test  = Dataset::load_emnist(test_img, test_lbl);

    std::cout << "Loaded train: " << train.X.size() << " samples, test: " << test.X.size() << "\n";

    const int IN = 28*28, OUT = 26;
    int hidden = 128;
    double lr = 0.05, momentum = 0.9;
    int epochs = 5, batch = 128;

    MLP net(IN, hidden, OUT, 42);

    std::vector<size_t> order(train.X.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 g(42);

    auto eval = [&](const Dataset& d) {
        int correct=0;
        for (size_t i=0;i<d.X.size();i++) {
            auto c = net.forward(d.X[i]);
            int pred = int(std::max_element(c.p.begin(), c.p.end()) - c.p.begin());
            if (pred==d.y[i]) correct++;
        }
        return double(correct)/d.X.size();
    };

    for (int e=1;e<=epochs;e++) {
        std::shuffle(order.begin(), order.end(), g);
        double epoch_loss=0;
        int steps = train.X.size()/batch;

        auto t0 = std::chrono::high_resolution_clock::now();

        for (int s=0;s<steps;s++) {
            int bsz = batch;
            MLP::Grads accum{
                std::vector<std::vector<double>>(hidden, std::vector<double>(IN,0)),
                std::vector<std::vector<double>>(OUT, std::vector<double>(hidden,0)),
                std::vector<double>(hidden,0),
                std::vector<double>(OUT,0)
            };
            for (int b=0;b<bsz;b++) {
                size_t i = order[s*batch+b];
                auto cache = net.forward(train.X[i]);
                auto yhot = Dataset::one_hot(train.y[i], OUT);
                epoch_loss += cross_entropy(cache.p, yhot);
                auto g = net.backward(cache, yhot);
                for (int j=0;j<hidden;j++) {
                    for (int k=0;k<IN;k++) accum.dW1[j][k]+=g.dW1[j][k];
                    accum.db1[j]+=g.db1[j];
                }
                for (int j=0;j<OUT;j++) {
                    for (int k=0;k<hidden;k++) accum.dW2[j][k]+=g.dW2[j][k];
                    accum.db2[j]+=g.db2[j];
                }
            }
            net.sgd_momentum_step(accum, lr, momentum, bsz);
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1-t0).count();

        double train_acc = eval(train);
        double test_acc = eval(test);

        std::cout << "Epoch " << e << " loss=" << epoch_loss/steps/batch
                  << " train_acc=" << train_acc
                  << " test_acc=" << test_acc
                  << " time=" << sec << "s\n";
    }
}
