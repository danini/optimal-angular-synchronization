// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
//
// Using the header-only engine from C++:
//   cmake -B build -DOPTROT1D_BUILD_PYTHON=OFF -DOPTROT1D_BUILD_EXAMPLES=ON
//   cmake --build build -j && ./build/quickstart

#include <cmath>
#include <cstdio>
#include <random>
#include <utility>
#include <vector>

#include "optrot1d/rotation_averaging_1d.h"

int main() {
    const int N = 30;
    const double kTwoPi = 2.0 * M_PI;
    std::mt19937 rng(0);
    std::uniform_real_distribution<double> uniform(0.0, kTwoPi);
    std::normal_distribution<double> noise(0.0, 1.0 * M_PI / 180.0);
    std::bernoulli_distribution is_outlier(0.5);

    // Ground truth and a fully connected graph with 50% outliers.
    std::vector<double> theta(N);
    for (int i = 1; i < N; ++i) theta[i] = uniform(rng);

    std::vector<std::pair<int, int>> edges;
    std::vector<double> rel_angles;
    for (int i = 0; i < N; ++i) {
        for (int j = i + 1; j < N; ++j) {
            double r = is_outlier(rng) ? uniform(rng)
                                       : std::fmod(theta[j] - theta[i] + noise(rng) + 2 * kTwoPi, kTwoPi);
            edges.emplace_back(i, j);
            rel_angles.push_back(r);
        }
    }

    // inlier threshold 5 deg, 12 resolution levels, inlier-mask cutoff 20 deg
    RotAvg1DResult res = solve_1d_rotation_averaging(
        N, edges, rel_angles, /*inlier_threshold_deg=*/5.0, /*num_levels=*/12,
        /*sigma_deg=*/-1.0, /*classification_threshold_deg=*/20.0,
        /*bridge_components=*/true, /*use_irls=*/true, /*use_l1=*/true,
        /*verbose=*/false);

    // Error after removing the global rotation (node 0 is the gauge).
    double max_err = 0.0;
    for (int i = 0; i < N; ++i) {
        double d = std::fmod(std::abs((res.angles[i] - res.angles[0]) - theta[i]), kTwoPi);
        max_err = std::max(max_err, std::min(d, kTwoPi - d) * 180.0 / M_PI);
    }
    std::printf("certified: %s, gap %.4f, max error %.2f deg\n",
                res.certified ? "yes" : "no", res.gap, max_err);
    return 0;
}
