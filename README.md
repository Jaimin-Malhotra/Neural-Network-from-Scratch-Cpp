
# Neural Network from Scratch in C++ — Letter Classification (UCI Letters)

This project implements a **fully from-scratch** (no ML libraries) feedforward neural network in **C++17** and trains it to classify letters **A–Z** using the classic **UCI Letter Recognition** dataset (20,000 samples, 16 features).

> Dataset: https://archive.ics.uci.edu/dataset/59/letter+recognition  
> File used: `letter-recognition.data`

## Features
- Minimal, dependency-free C++ (only uses the standard library)
- 2-layer MLP (input 16 → hidden 64 → output 26), ReLU + Softmax
- Xavier/Glorot initialization
- Cross-entropy loss
- Mini-batch SGD with momentum
- Train/val/test split from the CSV
- CSV parser for the UCI format
- Reproducible with seed control

## Build
Requires **CMake ≥ 3.12** and a C++17 compiler (GCC/Clang/MSVC).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Get the dataset
Download the CSV to the `data/` folder:

```bash
mkdir -p data
curl -L -o data/letter-recognition.data https://archive.ics.uci.edu/ml/machine-learning-databases/letter-recognition/letter-recognition.data
```

(If `curl` isn't available, use `wget` or download via browser and place it as `data/letter-recognition.data`.)

## Run
```bash
./build/nn_letters --data data/letter-recognition.data --epochs 15 --batch 128 --lr 0.05 --momentum 0.9 --seed 42
```

### Flags
- `--data PATH` : path to `letter-recognition.data`
- `--epochs N`  : training epochs (default 15)
- `--batch N`   : mini-batch size (default 128)
- `--lr F`      : learning rate (default 0.05)
- `--momentum F`: SGD momentum (default 0.9)
- `--hidden N`  : hidden layer width (default 64)
- `--val 0..1`  : validation fraction (default 0.1)
- `--test 0..1` : test fraction (default 0.1)
- `--seed N`    : RNG seed (default 42)
- `--shuffle 0/1`: shuffle each epoch (default 1)

## Expected results
A simple 2-layer MLP like this typically reaches **~85–90% test accuracy** on UCI Letters with decent hyperparameters. Your exact results may vary.

## Project layout
```
.
├─ CMakeLists.txt
├─ README.md
├─ src/
│  ├─ main.cpp
│  ├─ dataset.h
│  ├─ network.h
│  ├─ utils.h
└─ data/ (you add the CSV here)
```

## Notes
- This is intentionally simple to show the end-to-end implementation; no BLAS, no external ML libs.
- You can extend to deeper nets, different activations/optimizers, regularization, etc.
