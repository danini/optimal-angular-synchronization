// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include <queue>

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
          verbose_(verbose)
    {
        precompute_compat(pairs, rel_angles, search_threshold_rad, sigma_rad);
        build_adjacency(pairs);
    }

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

                    for (auto& [nb, edge_idx, is_forward] : adj_[node]) {
                        int nb_bin = labels[nb];
                        // Look up compatible pairs
                        if (is_forward) {
                            // Edge: (node, nb), compat stored as (node_bin, nb_bin, w)
                            for (auto& [ba, bb, w] : edge_compat_fwd_[edge_idx]) {
                                if (bb == nb_bin) {
                                    scores[ba] += w;
                                }
                            }
                        } else {
                            // Edge: (nb, node), compat stored as (nb_bin, node_bin, w)
                            for (auto& [ba, bb, w] : edge_compat_fwd_[edge_idx]) {
                                if (ba == nb_bin) {
                                    scores[bb] += w;
                                }
                            }
                        }
                    }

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

private:
    int N_, K_, max_iter_;
    int fixed_cam_, fixed_bin_;
    bool verbose_;

    // Edge compatibility: for each undirected edge, store (ba, bb, w)
    struct CompatTriple { int ba, bb; double w; };
    std::vector<std::vector<CompatTriple>> edge_compat_fwd_;

    // Per-node adjacency: (neighbor, edge_idx, is_forward)
    struct AdjEntry { int neighbor; int edge_idx; bool is_forward; };
    std::vector<std::vector<AdjEntry>> adj_;

    void precompute_compat(
        const std::vector<std::pair<int,int>>& pairs,
        const std::vector<double>& rel_angles,
        double search_rad,
        double sigma_rad)
    {
        double bin_width = 2.0 * M_PI / K_;
        double sigma2_inv = 1.0 / (2.0 * sigma_rad * sigma_rad);
        int E = pairs.size();

        edge_compat_fwd_.resize(E);

        for (int k = 0; k < E; k++) {
            for (int bi = 0; bi < K_; bi++) {
                double center_i = bin_width * (bi + 0.5);
                for (int bj = 0; bj < K_; bj++) {
                    double center_j = bin_width * (bj + 0.5);
                    double predicted = std::fmod(center_j - center_i + 4 * M_PI, 2 * M_PI);

                    double d = predicted - rel_angles[k];
                    d = std::fmod(std::abs(d) + M_PI, 2.0 * M_PI) - M_PI;
                    d = std::abs(d);

                    if (d < search_rad) {
                        double w = std::exp(-d * d * sigma2_inv);
                        edge_compat_fwd_[k].push_back({bi, bj, w});
                    }
                }
            }
        }
    }

    void build_adjacency(const std::vector<std::pair<int,int>>& pairs) {
        adj_.resize(N_);
        for (int k = 0; k < (int)pairs.size(); k++) {
            int i = pairs[k].first;
            int j = pairs[k].second;
            adj_[i].push_back({j, k, true});   // forward edge (i,j)
            adj_[j].push_back({i, k, false});   // reverse edge (j,i)
        }
    }

    void greedy_init(std::vector<int>& labels) {
        // BFS from fixed camera, assigning bins greedily
        labels.assign(N_, 0);
        labels[fixed_cam_] = fixed_bin_;

        std::vector<bool> visited(N_, false);
        visited[fixed_cam_] = true;
        std::queue<int> q;
        q.push(fixed_cam_);

        double bin_width = 2.0 * M_PI / K_;

        while (!q.empty()) {
            int u = q.front(); q.pop();
            double u_center = bin_width * (labels[u] + 0.5);

            for (auto& [v, edge_idx, is_forward] : adj_[u]) {
                if (visited[v]) continue;
                visited[v] = true;
                q.push(v);

                // Find best bin for v based on edge measurement and u's assignment
                double best_w = -1;
                int best_bin = 0;

                for (auto& [ba, bb, w] : edge_compat_fwd_[edge_idx]) {
                    int u_bin = is_forward ? ba : bb;
                    int v_bin = is_forward ? bb : ba;
                    if (u_bin == labels[u] && w > best_w) {
                        best_w = w;
                        best_bin = v_bin;
                    }
                }
                labels[v] = best_bin;
            }
        }
    }

    double compute_energy(const std::vector<int>& labels) {
        double energy = 0;
        for (int k = 0; k < (int)edge_compat_fwd_.size(); k++) {
            // Only count each undirected edge once
            for (auto& [ba, bb, w] : edge_compat_fwd_[k]) {
                // pairs[k] = (i, j), check labels[i]=ba and labels[j]=bb
                // We need to know i and j but don't store them here
                // Actually we need to match against labels
                // This is slow - let's precompute
            }
        }
        // Recompute properly
        return compute_energy_with_adj(labels);
    }

    double compute_energy_with_adj(const std::vector<int>& labels) {
        double energy = 0;
        // Iterate over all edges via adjacency
        // But avoid double counting: only count forward edges
        for (int i = 0; i < N_; i++) {
            for (auto& [j, edge_idx, is_forward] : adj_[i]) {
                if (!is_forward) continue;  // skip reverse to avoid double count
                int bi = labels[i];
                int bj = labels[j];
                for (auto& [ba, bb, w] : edge_compat_fwd_[edge_idx]) {
                    if (ba == bi && bb == bj) {
                        energy += w;
                        break;
                    }
                }
            }
        }
        return energy;
    }
};
