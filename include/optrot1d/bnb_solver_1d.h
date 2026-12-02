// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include <chrono>

#include "icm_solver_1d.h"
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <atomic>
#include <iomanip>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif

/**
 * Branch-and-bound solver for globally optimal 1D rotation averaging MRF.
 *
 * Key optimizations:
 * 1. ICM-GUIDED LABEL PRUNING: branching factor K (~64) → ~3-5.
 * 2. NODE-CONSTRAINED BOUND: orders of magnitude tighter than per-edge.
 * 3. PARALLEL FRONTIER: the top of the tree is expanded breadth-first until
 *    there are several open subproblems per thread; the subtrees are then
 *    searched in parallel, sharing the incumbent for pruning.
 *
 * A completed search proves the incumbent optimal among all labelings with
 * l_i in F_i, the ICM-pruned feasible sets (Theorem 4 of the paper); labels
 * pruned from F_i are not covered. If the budget runs out, the reported gap
 * is measured against max(incumbent, largest bound among the open nodes).
 */

namespace bnb {

struct BnBResult {
    std::unordered_map<int, int> assignment;
    double energy;
    bool certified_optimal;
    long long nodes_explored;
    double final_gap = 0;  // relative gap vs tightest node-constrained bound
};

class BnBSolver {
public:
    BnBSolver(
        int N, int K,
        const std::vector<std::pair<int,int>>& pairs,
        const std::vector<double>& rel_angles,
        double search_rad, double sigma_rad,
        int fixed_camera = 0, int fixed_bin = 0,
        bool verbose = true,
        int num_threads = 0)  // <= 0: OpenMP default (OMP_NUM_THREADS, else all cores)
        : N_(N), K_(K), fixed_cam_(fixed_camera), fixed_bin_(fixed_bin),
          verbose_(verbose), num_threads_(num_threads), pairs_(pairs)
    {
        precompute(rel_angles, search_rad, sigma_rad);
        compute_feasible_labels();
    }

    BnBResult solve(int max_restarts_icm = 100, long long max_nodes = 50000000,
                     double max_time_sec = 10.0,
                     double init_energy = -1e300,
                     const std::unordered_map<int, int>* init_assignment = nullptr) {
        BnBResult result;
        result.certified_optimal = false;
        result.nodes_explored = 0;

        if (init_assignment) {
            // The caller's incumbent (in the pipeline: the best of multi-start
            // ICM and TRW-S) seeds the primal and the feasible sets; running
            // multi-start ICM again here would only repeat that work.
            best_primal_.store(init_energy);
            best_assignment_ = *init_assignment;
        } else {
            ICM1DSolver icm(N_, K_, pairs_, rel_angles_, search_rad_, sigma_rad_,
                            100, fixed_cam_, fixed_bin_, false);
            auto icm_result = icm.solve(max_restarts_icm);
            best_primal_.store(icm_result.energy);
            best_assignment_ = icm_result.assignment;
        }
        nodes_explored_.store(0);
        max_nodes_ = max_nodes;
        start_time_ = std::chrono::high_resolution_clock::now();
        max_time_sec_ = max_time_sec;

        // Compute feasible labels using ICM solution
        compute_feasible_from_icm();

        // Compute initial upper bound
        double init_ub = 0;
        for (int e = 0; e < (int)pairs_.size(); e++)
            init_ub += max_edge_[e];

        // Compute tighter node-constrained bound at root
        std::vector<int> assignment(N_, -1);
        assignment[fixed_cam_] = fixed_bin_;
        double node_ub = compute_node_bound(assignment);
        double tight_gap = (node_ub - best_primal_.load()) / std::max(1.0, node_ub);

        if (verbose_) {
            int total_feasible = 0;
            int min_f = K_, max_f = 0;
            for (int i = 0; i < N_; i++) {
                total_feasible += feasible_[i].size();
                min_f = std::min(min_f, (int)feasible_[i].size());
                max_f = std::max(max_f, (int)feasible_[i].size());
            }
            std::cout << "  BnB init: primal=" << best_primal_.load()
                      << " node_ub=" << node_ub
                      << " gap=" << tight_gap
                      << " feasible: avg=" << (double)total_feasible / N_
                      << " min=" << min_f << " max=" << max_f
                      << std::endl;
        }

        // If already certified by tight bound, skip BnB
        if (tight_gap < 0.005) {
            result.assignment = best_assignment_;
            result.energy = best_primal_.load();
            result.certified_optimal = true;
            result.nodes_explored = 0;
            result.final_gap = std::max(0.0, tight_gap);
            if (verbose_)
                std::cout << "  BnB: certified by node-bound (no search)" << std::endl;
            return result;
        }

        // Split the top of the tree into subproblems and search them in parallel.
        // open_ub is the largest bound among the nodes left open when the
        // budget ran out, or -inf if the search finished.
        double open_ub = parallel_branch(assignment, node_ub);

        result.assignment = best_assignment_;
        result.energy = best_primal_.load();
        result.nodes_explored = nodes_explored_.load();

        // Every labeling in prod F_i scores at most max(incumbent, open_ub):
        // explored and pruned subtrees cannot beat the incumbent. The root
        // bound is valid too, so keep the smaller of the two.
        bool search_complete = open_ub == -std::numeric_limits<double>::infinity();
        double ub = std::min(node_ub, std::max(result.energy, open_ub));
        double final_gap = (ub - result.energy) / std::max(1.0, ub);
        // Certified if the search finished, or if the root-bound gap is below
        // 1% (a tolerance rule that is not part of the paper's Algorithm 1).
        double root_gap = (node_ub - result.energy) / std::max(1.0, node_ub);
        result.certified_optimal = search_complete || (root_gap < 0.01);
        result.final_gap = std::max(0.0, final_gap);

        if (verbose_) {
            std::cout << "  BnB done: energy=" << result.energy
                      << " nodes=" << result.nodes_explored
                      << " gap=" << std::fixed << std::setprecision(4) << final_gap
                      << (result.certified_optimal ? " CERTIFIED" : "")
                      << std::endl;
        }

        return result;
    }

private:
    int N_, K_;
    int fixed_cam_, fixed_bin_;
    bool verbose_;
    int num_threads_;
    const std::vector<std::pair<int,int>>& pairs_;
    std::vector<double> rel_angles_;
    double search_rad_, sigma_rad_;

    std::vector<std::vector<double>> compat_;
    std::vector<std::vector<double>> max_i_;
    std::vector<std::vector<double>> max_j_;
    std::vector<double> max_edge_;
    std::vector<std::vector<std::pair<int, bool>>> adj_;
    std::vector<std::vector<int>> feasible_;

    // Shared across threads (atomic for primal, mutex for assignment)
    std::atomic<double> best_primal_;
    std::unordered_map<int, int> best_assignment_;
    std::atomic<long long> nodes_explored_;
    long long max_nodes_;
    std::chrono::high_resolution_clock::time_point start_time_;
    double max_time_sec_ = 10.0;

    #ifdef _OPENMP
    omp_lock_t assignment_lock_;
    #endif

    void precompute(const std::vector<double>& rel_angles,
                    double search_rad, double sigma_rad) {
        rel_angles_ = rel_angles;
        search_rad_ = search_rad;
        sigma_rad_ = sigma_rad;

        int E = pairs_.size();
        double bin_width = 2.0 * M_PI / K_;
        double sigma2_inv = 1.0 / (2.0 * sigma_rad * sigma_rad);

        compat_.resize(E);
        max_i_.resize(E);
        max_j_.resize(E);
        max_edge_.resize(E);

        for (int e = 0; e < E; e++) {
            compat_[e].assign(K_ * K_, 0.0);
            max_i_[e].assign(K_, 0.0);
            max_j_[e].assign(K_, 0.0);

            for (int bi = 0; bi < K_; bi++) {
                double ci = bin_width * (bi + 0.5);
                for (int bj = 0; bj < K_; bj++) {
                    double cj = bin_width * (bj + 0.5);
                    double pred = std::fmod(cj - ci + 4 * M_PI, 2 * M_PI);
                    double d = pred - rel_angles[e];
                    d = std::fmod(std::abs(d) + M_PI, 2.0 * M_PI) - M_PI;
                    d = std::abs(d);
                    double w = 0;
                    if (d < search_rad)
                        w = std::exp(-d * d * sigma2_inv);
                    compat_[e][bi * K_ + bj] = w;
                    max_i_[e][bi] = std::max(max_i_[e][bi], w);
                    max_j_[e][bj] = std::max(max_j_[e][bj], w);
                }
            }
            max_edge_[e] = *std::max_element(compat_[e].begin(), compat_[e].end());
        }

        adj_.resize(N_);
        for (int e = 0; e < E; e++) {
            adj_[pairs_[e].first].push_back({e, true});
            adj_[pairs_[e].second].push_back({e, false});
        }

        #ifdef _OPENMP
        omp_init_lock(&assignment_lock_);
        #endif
    }

    void compute_feasible_labels() {
        feasible_.resize(N_);
    }

    void compute_feasible_from_icm() {
        for (int i = 0; i < N_; i++) {
            feasible_[i].clear();
            int icm_label = best_assignment_.count(i) ? best_assignment_.at(i) : 0;

            std::vector<double> reward_per_label(K_, 0.0);
            for (auto& [e, is_first] : adj_[i]) {
                int other = is_first ? pairs_[e].second : pairs_[e].first;
                int other_label = best_assignment_.count(other) ? best_assignment_.at(other) : 0;
                for (int k = 0; k < K_; k++) {
                    double w = is_first ? compat_[e][k * K_ + other_label]
                                       : compat_[e][other_label * K_ + k];
                    reward_per_label[k] += w;
                }
            }

            double max_reward = *std::max_element(reward_per_label.begin(), reward_per_label.end());
            double threshold = max_reward * 0.3;

            for (int k = 0; k < K_; k++) {
                if (reward_per_label[k] >= threshold)
                    feasible_[i].push_back(k);
            }

            if (std::find(feasible_[i].begin(), feasible_[i].end(), icm_label) == feasible_[i].end())
                feasible_[i].push_back(icm_label);

            if (feasible_[i].size() < 3) {
                for (int d = -2; d <= 2; d++) {
                    int k = (icm_label + d + K_) % K_;
                    if (std::find(feasible_[i].begin(), feasible_[i].end(), k) == feasible_[i].end())
                        feasible_[i].push_back(k);
                }
            }
        }
    }

    // Symmetric "halved free-free" upper bound.
    //
    //   bar_E = sum_{both fixed} w(l_i,l_j)
    //         + sum_{i free} max_{k in F_i} [
    //               sum_{j fixed neighbor} w(k, l_j)
    //             + (1/2) sum_{j free neighbor} max_{l in F_j} w(k, l)
    //           ].
    //
    // For any assignment l with l_i in F_i:  E(l) <= bar_E.
    // Proof: each free-free edge contributes max_l w(l_i, l) + max_l w(l, l_j) >= 2 w(l_i, l_j)
    // before halving, so halving once at each endpoint counts the true edge weight at
    // most once.  No translation-invariance assumption is needed; the bound is valid for
    // any pruned F_i.
    double compute_node_bound(const std::vector<int>& assignment) const {
        double bound = 0;

        for (int e = 0; e < (int)pairs_.size(); e++) {
            int i = pairs_[e].first, j = pairs_[e].second;
            if (assignment[i] >= 0 && assignment[j] >= 0) {
                bound += compat_[e][assignment[i] * K_ + assignment[j]];
            }
        }

        for (int node = 0; node < N_; node++) {
            if (assignment[node] >= 0) continue;
            double best_node_contrib = -1e18;
            for (int k : feasible_[node]) {
                double contrib = 0;
                for (auto& [e, is_first] : adj_[node]) {
                    int other = is_first ? pairs_[e].second : pairs_[e].first;
                    int other_label = assignment[other];
                    if (other_label >= 0) {
                        contrib += is_first ? compat_[e][k * K_ + other_label]
                                           : compat_[e][other_label * K_ + k];
                    } else {
                        double max_w = 0;
                        for (int l : feasible_[other]) {
                            double w = is_first ? compat_[e][k * K_ + l]
                                               : compat_[e][l * K_ + k];
                            max_w = std::max(max_w, w);
                        }
                        contrib += 0.5 * max_w;
                    }
                }
                best_node_contrib = std::max(best_node_contrib, contrib);
            }
            bound += best_node_contrib;
        }

        return bound;
    }

    int choose_branch_node(const std::vector<int>& assignment) const {
        int best = -1;
        int best_free_edges = -1;
        for (int i = 0; i < N_; i++) {
            if (assignment[i] >= 0) continue;
            int free_edges = 0;
            for (auto& [e, is_first] : adj_[i]) {
                int other = is_first ? pairs_[e].second : pairs_[e].first;
                if (assignment[other] < 0) free_edges++;
            }
            if (free_edges > best_free_edges) {
                best_free_edges = free_edges;
                best = i;
            }
        }
        return best;
    }

    bool time_exceeded() const {
        auto now = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(now - start_time_).count();
        return elapsed > max_time_sec_;
    }

    double compute_energy(const std::vector<int>& assignment) const {
        double energy = 0;
        for (int e = 0; e < (int)pairs_.size(); e++)
            energy += compat_[e][assignment[pairs_[e].first] * K_ + assignment[pairs_[e].second]];
        return energy;
    }

    void update_best(double energy, const std::vector<int>& assignment) {
        // Lock-free check first
        if (energy <= best_primal_.load()) return;

        #ifdef _OPENMP
        omp_set_lock(&assignment_lock_);
        #endif
        if (energy > best_primal_.load()) {
            best_primal_.store(energy);
            best_assignment_.clear();
            for (int i = 0; i < N_; i++)
                best_assignment_[i] = assignment[i];
        }
        #ifdef _OPENMP
        omp_unset_lock(&assignment_lock_);
        #endif
    }

    // Open subproblems per thread in the parallel frontier. Subtree sizes vary
    // by orders of magnitude, so several per thread keep the dynamic schedule
    // balanced.
    static constexpr int kSubproblemsPerThread = 8;

    struct Subproblem {
        std::vector<int> assignment;
        double ub;
    };

    bool budget_exhausted() const {
        return nodes_explored_.load() > max_nodes_ || time_exceeded();
    }

    /**
     * Expand the tree breadth-first from the root until at least `target`
     * open subproblems remain (or the tree is exhausted). Pruned children are
     * dropped and complete assignments are scored, so every subproblem left
     * in the frontier still needs a search.
     */
    std::vector<Subproblem> build_frontier(const std::vector<int>& root, double root_ub,
                                           int target, int& depth) {
        std::vector<Subproblem> frontier;
        frontier.push_back({root, root_ub});
        depth = 0;

        while ((int)frontier.size() < target && !budget_exhausted()) {
            std::vector<Subproblem> next;
            for (auto& sp : frontier) {
                if (sp.ub <= best_primal_.load() + 1e-6) continue;
                int node = choose_branch_node(sp.assignment);
                if (node < 0) {
                    update_best(compute_energy(sp.assignment), sp.assignment);
                    continue;
                }
                nodes_explored_.fetch_add(1);
                for (int k : feasible_[node]) {
                    sp.assignment[node] = k;
                    double cub = compute_node_bound(sp.assignment);
                    if (cub > best_primal_.load() + 1e-6)
                        next.push_back({sp.assignment, cub});
                }
            }
            frontier.swap(next);
            ++depth;
            if (frontier.empty()) break;
        }

        // Most promising subtrees first.
        std::sort(frontier.begin(), frontier.end(),
                  [](const Subproblem& a, const Subproblem& b) { return a.ub > b.ub; });
        return frontier;
    }

    /**
     * Parallel search: split the top of the tree into a frontier of open
     * subproblems, then run a serial depth-first search on each, with the
     * subproblems handed out to threads dynamically. Threads share the
     * incumbent (best_primal_) for pruning.
     *
     * Returns the largest bound among the nodes left open when the budget ran
     * out, or -inf if the search finished.
     */
    double parallel_branch(const std::vector<int>& root_assignment, double root_ub) {
        int threads = 1;
        #ifdef _OPENMP
        threads = num_threads_ > 0 ? num_threads_ : omp_get_max_threads();
        #endif

        int depth = 0;
        std::vector<Subproblem> frontier = build_frontier(
            root_assignment, root_ub, threads > 1 ? kSubproblemsPerThread * threads : 1, depth);

        if (verbose_) {
            std::cout << "  BnB parallel: " << frontier.size()
                      << " subproblems at depth " << depth
                      << " on " << threads << " threads" << std::endl;
        }

        double open_ub = -std::numeric_limits<double>::infinity();
        #ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(max : open_ub)
        #endif
        for (int c = 0; c < (int)frontier.size(); c++) {
            Subproblem& sp = frontier[c];
            if (sp.ub <= best_primal_.load() + 1e-6) continue;      // pruned
            if (budget_exhausted()) {                               // never searched
                open_ub = std::max(open_ub, sp.ub);
                continue;
            }
            open_ub = std::max(open_ub, branch_serial(sp.assignment, sp.ub));
        }
        return open_ub;
    }

    /**
     * Serial depth-first search below one node (called from each thread with
     * its own assignment copy). `ub` is the node's bound, already computed by
     * the caller. Reads best_primal_ atomically for pruning.
     *
     * Returns -inf if the subtree was searched completely (explored or
     * pruned). If the budget ran out first, returns the largest bound among
     * the nodes left open, so max(incumbent, return value) bounds every
     * labeling in the subtree.
     */
    double branch_serial(std::vector<int>& assignment, double ub) {
        constexpr double kClosed = -std::numeric_limits<double>::infinity();
        nodes_explored_.fetch_add(1);
        if (ub <= best_primal_.load() + 1e-6) return kClosed;
        if (budget_exhausted()) return ub;

        int branch_node = choose_branch_node(assignment);
        if (branch_node < 0) {  // all nodes fixed
            update_best(compute_energy(assignment), assignment);
            return kClosed;
        }

        struct Candidate { int label; double ub; };
        std::vector<Candidate> candidates;
        candidates.reserve(feasible_[branch_node].size());

        for (int k : feasible_[branch_node]) {
            assignment[branch_node] = k;
            double cub = compute_node_bound(assignment);
            assignment[branch_node] = -1;
            if (cub > best_primal_.load() + 1e-6)
                candidates.push_back({k, cub});
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.ub > b.ub; });

        double open_ub = kClosed;
        for (auto& [label, cub] : candidates) {
            // Sorted by bound: once one candidate is pruned, so are the rest.
            if (cub <= best_primal_.load() + 1e-6) break;
            // Out of budget: the remaining candidates stay open, and this one
            // has the largest bound among them.
            if (budget_exhausted()) { open_ub = std::max(open_ub, cub); break; }
            assignment[branch_node] = label;
            open_ub = std::max(open_ub, branch_serial(assignment, cub));
            assignment[branch_node] = -1;
        }
        return open_ub;
    }
};

} // namespace bnb
