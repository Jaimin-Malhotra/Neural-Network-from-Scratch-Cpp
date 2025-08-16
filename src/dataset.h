#pragma once
#include <string>
#include <vector>
#include <fstream>
#include <stdexcept>
#include <cstdint>

struct Dataset {
    std::vector<std::vector<double>> X;
    std::vector<int> y;

    static uint32_t read_uint32(std::ifstream& f) {
        unsigned char b[4];
        f.read(reinterpret_cast<char*>(b), 4);
        return (uint32_t(b[0])<<24) | (uint32_t(b[1])<<16) | (uint32_t(b[2])<<8) | uint32_t(b[3]);
    }

    static void load_images(const std::string& path, std::vector<std::vector<double>>& X) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Could not open " + path);

        uint32_t magic = read_uint32(f);
        if (magic != 2051) throw std::runtime_error("Invalid magic in images file");

        uint32_t num = read_uint32(f);
        uint32_t rows = read_uint32(f);
        uint32_t cols = read_uint32(f);
        int size = rows * cols;

        X.resize(num, std::vector<double>(size));
        for (uint32_t i=0;i<num;i++) {
            for (int j=0;j<size;j++) {
                unsigned char pixel;
                f.read((char*)&pixel, 1);
                X[i][j] = pixel / 255.0; // normalize 0..1
            }
        }
    }

    static void load_labels(const std::string& path, std::vector<int>& y) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Could not open " + path);

        uint32_t magic = read_uint32(f);
        if (magic != 2049) throw std::runtime_error("Invalid magic in labels file");

        uint32_t num = read_uint32(f);
        y.resize(num);
        for (uint32_t i=0;i<num;i++) {
            unsigned char label;
            f.read((char*)&label, 1);
            y[i] = int(label) - 1; // EMNIST Letters: labels 1..26
        }
    }

    static Dataset load_emnist(const std::string& img_path, const std::string& lbl_path) {
        Dataset d;
        load_images(img_path, d.X);
        load_labels(lbl_path, d.y);
        if (d.X.size() != d.y.size()) throw std::runtime_error("Images and labels size mismatch");
        return d;
    }

    static std::vector<double> one_hot(int cls, int n=26) {
        std::vector<double> v(n, 0.0);
        v[cls] = 1.0;
        return v;
    }
};
