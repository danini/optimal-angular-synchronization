// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include <queue>
#include "circular_mrf.h"

#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <iostream>

/**
 * ICM (Iterated Conditional Modes) solver for 1D rotation averaging MRF.
 *
 * Directly optimizes the integer MRF objective (no LP relaxation).
 * Uses multiple random restarts to escape local optima.
 *
 * Much simpler and more effective than TRW-S for this problem because:
 * 1. Directly optimizes the integer objective
 * 2. Random restarts explore the solution space effectively
 * 3. For dense graphs, converges quickly (few iterations)
 */

struct ICM1DResult {
    std::unordered_map<int, int> assignment;   // node -> bin index
    std::unordered_map<int, double> angles;    // node -> angle (bin center)
    double energy = 0;
    int best_restart = 0;
};

class ICM1DSolver {
public:
    ICM1DSolver(
        int camera_number,
        int num_bins,
        const std::vector<std::pair<int,int>>& pairs,
        const std::vector<double>& rel_angles,
        double search_threshold_rad,
        double sigma_rad,
        int max_iterations = 100,
        int fixed_camera = 0,
        int fixed_bin = 0,
        bool verbose = true)
        : N_(camera_number), K_(num_bins), max_iter_(max_iterations),
          fixed_cam_(fixed_camera), fixed_bin_(fixed_bin),
          verbose_(verbose), model_(camera_number, num_bins, pairs, rel_angles,
                                    search_threshold_rad, sigma_rad) {}

    ICM1DResult solve(int num_restarts = 50,
                      const std::vector<int>* init_labels = nullptr) {
        ICM1DResult best;
        best.energy = -1e18;

        for (int restart = 0; restart < num_restarts; restart++) {
            std::mt19937 rng(restart * 7919 + 42);

            // Initialize: random assignment
            std::vector<int> labels(N_);
            if (restart == 0) {
                // First restart: use a greedy initialization
                greedy_init(labels);
            } else if (restart == 1 && init_labels && (int)init_labels->size() == N_) {
                // Caller-provided warm start (e.g. continuous spanning-tree
                // integration): avoids the per-step bin-rounding random walk
                // that the greedy bin-space init accumulates on long chains.
                labels = *init_labels;
            } else {
                std::uniform_int_distribution<int> dist(0, K_ - 1);
                for (int i = 0; i < N_; i++) labels[i] = dist(rng);
            }
            labels[fixed_cam_] = fixed_bin_;

            // ICM iterations
            double energy = compute_energy(labels);

            for (int iter = 0; iter < max_iter_; iter++) {
                bool changed = false;

                // Random node ordering
                std::vector<int> order(N_);
                std::iota(order.begin(), order.end(), 0);
                std::shuffle(order.begin(), order.end(), rng);

                for (int node : order) {
                    if (node == fixed_cam_) continue;

                    // Find best bin for this node given current neighbors
                    int best_bin = labels[node];
                    double best_score = -1e18;

                    // Compute score for each candidate bin
                    // Only check bins that are compatible with at least one neighbor
                    std::vector<double> scores(K_, 0.0);

                    model_.conditional_scores(node, labels, scores);

                    for (int b = 0; b < K_; b++) {
                        if (scores[b] > best_score) {
                            best_score = scores[b];
                            best_bin = b;
                        }
                    }

                    if (best_bin != labels[node]) {
                        labels[node] = best_bin;
                        changed = true;
                    }
                }

                if (!changed) break;
            }

            energy = compute_energy(labels);

            if (energy > best.energy) {
                best.energy = energy;
                best.best_restart = restart;
                for (int i = 0; i < N_; i++) {
                    best.assignment[i] = labels[i];
                }
            }
        }

        // Decode angles from bin assignment
        double bin_width = 2.0 * M_PI / K_;
        for (auto& [cam, bin] : best.assignment) {
            best.angles[cam] = bin_width * (bin + 0.5);
        }

        if (verbose_) {
            std::cout << "  ICM: best energy=" << best.energy
                      << " (restart " << best.best_restart << ")" << std::endl;
        }

        return best;
    }

    const optrot1d::CircularMRF& model() const { return model_; }

private:
    int N_, K_, max_iter_;
    int fixed_cam_, fixed_bin_;
    bool verbose_;

    optrot1d::CircularMRF model_;

    void greedy_init(std::vector<int>& labels) {
        labels.assign(N_, 0);
        labels[fixed_cam_] = fixed_bin_;
        std::vector<bool> visited(N_, false);
        visited[fixed_cam_] = true;
        std::queue<int> q;
        q.push(fixed_cam_);
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (const auto& nb : model_.adjacency[u]) {
                if (visited[nb.node]) continue;
                visited[nb.node] = true;
                q.push(nb.node);
                double best_w = -1;
                int best_bin = 0;
                for (int b = 0; b < K_; ++b) {
                    double w = nb.forward ? model_.weight(nb.edge, labels[u], b)
                                          : model_.weight(nb.edge, b, labels[u]);
                    if (w > best_w) { best_w = w; best_bin = b; }
                }
                labels[nb.node] = best_bin;
            }
        }
    }

    double compute_energy(const std::vector<int>& labels) const {
        return model_.energy(labels);
    }
};
