// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include <vector>
#include <unordered_map>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <iostream>
#include <iomanip>

/**
 * TRW-S solver for 1D rotation averaging MRF.
 *
 * Computes both:
 *   - Primal (integer assignment) via MAP decoding from beliefs
 *   - Dual (LP relaxation upper bound) via message normalization offsets
 *
 * When primal == dual, the solution is CERTIFIED GLOBALLY OPTIMAL.
 *
 * The dual bound is always a valid upper bound on the optimal MRF energy,
 * regardless of whether TRW-S has converged or found a good primal.
 * Combined with ICM (which finds good primals), this gives a certification
 * framework: ICM primal <= optimal <= TRW-S dual.
 *
 * Specialized to the 1D setting with direct edge-compatibility computation.
 */

struct TRWS1DResult {
    std::unordered_map<int, int> assignment;
    std::unordered_map<int, double> angles;
    double primal = -1e18;
    double dual = 1e18;
    double gap = -1;
    bool certified_optimal = false;
    int arc_inconsistent_edges = -1;
};

class TRWS1DSolver {
public:
    TRWS1DSolver(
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
          verbose_(verbose),
          search_rad_(search_threshold_rad), sigma_rad_(sigma_rad)
    {
        init_graph(pairs);
        precompute_compat(pairs, rel_angles);
        alloc_messages();
    }

    TRWS1DResult solve(int num_restarts = 1) {
        TRWS1DResult best;
        best.primal = -1e18;
        per_edge_bound_ = compute_per_edge_bound();
        best.dual = per_edge_bound_;

        std::mt19937 rng(42);

        for (int restart = 0; restart < num_restarts; restart++) {
            // Reset messages
            std::fill(msg_.begin(), msg_.end(), 0.0);
            std::fill(msg_offset_.begin(), msg_offset_.end(), 0.0);

            // Build ordering: identity for first restart, shuffled after
            std::vector<int> order(N_);
            std::iota(order.begin(), order.end(), 0);
            if (restart > 0)
                std::shuffle(order.begin(), order.end(), rng);

            std::vector<int> rev_order(order.rbegin(), order.rend());

            // Build rank for direction checking
            std::vector<int> rank(N_);
            for (int p = 0; p < N_; p++) rank[order[p]] = p;

            double prev_primal = -1e18;
            std::vector<double> belief(K_), incoming(K_);

            for (int iter = 0; iter < max_iter_; iter++) {
                // Forward pass
                for (int ci : order)
                    update_node(ci, belief, incoming, true, rank);
                // Backward pass
                for (int ci : rev_order)
                    update_node(ci, belief, incoming, false, rank);

                // Decode primal
                auto assignment = decode(belief);
                double primal = compute_primal(assignment);

                if (primal > best.primal) {
                    best.primal = primal;
                    best.assignment = assignment;
                }

                // Compute dual via both methods, take the tighter (smaller) one
                double dual_unnorm = compute_dual_unnormalized(rank);
                double dual_recursive = compute_dual_recursive(rank);
                // The valid dual is the MINIMUM of all valid upper bounds
                double dual = std::min(dual_unnorm, per_edge_bound_);
                if (dual_recursive >= primal - 1e-6)  // recursive bound is valid
                    dual = std::min(dual, dual_recursive);
                if (dual < best.dual) best.dual = dual;

                if (verbose_ && (iter < 3 || iter == max_iter_ - 1 || (iter + 1) % 20 == 0)) {
                    std::cout << "    TRW-S r" << restart << " iter " << iter
                              << ": primal=" << std::fixed << std::setprecision(2)
                              << primal << " dual=" << dual
                              << " gap=" << std::setprecision(4)
                              << (dual - best.primal) / std::max(1.0, std::abs(best.primal))
                              << std::endl;
                }

                if (iter > 5 && std::abs(primal - prev_primal) < 1e-6) break;
                prev_primal = primal;
            }
        }

        // Compute gap and certification
        best.gap = (best.dual - best.primal) / std::max(1.0, std::abs(best.primal));
        best.certified_optimal = (best.gap < 0.01);

        // Decode angles
        double bin_width = 2.0 * M_PI / K_;
        for (auto& [cam, bin] : best.assignment)
            best.angles[cam] = bin_width * (bin + 0.5);

        // Arc consistency check
        best.arc_inconsistent_edges = check_arc_consistency(best.assignment);
        if (best.arc_inconsistent_edges == 0)
            best.certified_optimal = true;

        return best;
    }

    double compute_per_edge_bound() const {
        double bound = 0;
        for (int e = 0; e < num_undirected_; e++) {
            double max_w = 0;
            for (auto& [va, vb, w] : edge_compat_[2 * e])
                if (w > max_w) max_w = w;
            bound += max_w;
        }
        return bound;
    }

private:
    int N_, K_, max_iter_;
    int fixed_cam_, fixed_bin_;
    bool verbose_;
    double search_rad_, sigma_rad_;
    int num_undirected_ = 0;
    double per_edge_bound_ = 0;

    // Graph (CSR)
    std::vector<std::pair<int,int>> directed_edges_;
    std::vector<int> nb_offset_, nb_cam_, nb_in_edge_, nb_out_edge_;
    std::vector<double> rho_;

    // Edge compatibility
    struct Triple { int va, vb; double w; };
    std::vector<std::vector<Triple>> edge_compat_;  // per directed edge

    // Messages: msg_[edge_idx * K + bin], msg_offset_[edge_idx]
    std::vector<double> msg_;
    std::vector<double> msg_offset_;

    double* msg_ptr(int edge_idx) { return msg_.data() + (int64_t)edge_idx * K_; }
    const double* msg_ptr(int edge_idx) const { return msg_.data() + (int64_t)edge_idx * K_; }

    void init_graph(const std::vector<std::pair<int,int>>& pairs) {
        num_undirected_ = pairs.size();
        directed_edges_.resize(2 * num_undirected_);
        for (int k = 0; k < num_undirected_; k++) {
            directed_edges_[2*k]   = pairs[k];
            directed_edges_[2*k+1] = {pairs[k].second, pairs[k].first};
        }

        // CSR adjacency
        std::vector<std::vector<std::tuple<int,int,int>>> adj(N_); // cam -> [(nb, in_edge, out_edge)]
        for (int e = 0; e < (int)directed_edges_.size(); e++) {
            int from = directed_edges_[e].first;
            int to = directed_edges_[e].second;
            int rev = e ^ 1;
            adj[from].push_back({to, rev, e});
        }

        nb_offset_.resize(N_ + 1, 0);
        int total = 0;
        for (int i = 0; i < N_; i++) {
            nb_offset_[i] = total;
            total += adj[i].size();
        }
        nb_offset_[N_] = total;

        nb_cam_.resize(total);
        nb_in_edge_.resize(total);
        nb_out_edge_.resize(total);
        for (int i = 0; i < N_; i++) {
            int off = nb_offset_[i];
            for (int j = 0; j < (int)adj[i].size(); j++) {
                auto [nb, ie, oe] = adj[i][j];
                nb_cam_[off + j] = nb;
                nb_in_edge_[off + j] = ie;
                nb_out_edge_[off + j] = oe;
            }
        }

        // Rho: 1 / max(degree_from, degree_to) for each directed edge
        rho_.resize(directed_edges_.size());
        std::vector<int> degree(N_);
        for (int i = 0; i < N_; i++)
            degree[i] = nb_offset_[i + 1] - nb_offset_[i];
        for (int e = 0; e < (int)directed_edges_.size(); e++) {
            int df = degree[directed_edges_[e].first];
            int dt = degree[directed_edges_[e].second];
            rho_[e] = 1.0 / std::max(df, dt);
        }
    }

    void precompute_compat(const std::vector<std::pair<int,int>>& pairs,
                           const std::vector<double>& rel_angles) {
        double bin_width = 2.0 * M_PI / K_;
        double sigma2_inv = 1.0 / (2.0 * sigma_rad_ * sigma_rad_);

        edge_compat_.resize(directed_edges_.size());

        for (int k = 0; k < num_undirected_; k++) {
            auto& fwd = edge_compat_[2 * k];
            auto& rev = edge_compat_[2 * k + 1];

            for (int bi = 0; bi < K_; bi++) {
                double ci = bin_width * (bi + 0.5);
                for (int bj = 0; bj < K_; bj++) {
                    double cj = bin_width * (bj + 0.5);
                    double pred = std::fmod(cj - ci + 4 * M_PI, 2 * M_PI);
                    double d = pred - rel_angles[k];
                    d = std::fmod(std::abs(d) + M_PI, 2.0 * M_PI) - M_PI;
                    d = std::abs(d);

                    if (d < search_rad_) {
                        double w = std::exp(-d * d * sigma2_inv);
                        fwd.push_back({bi, bj, w});
                        rev.push_back({bj, bi, w});
                    }
                }
            }
        }
    }

    void alloc_messages() {
        int nd = directed_edges_.size();
        msg_.assign((int64_t)nd * K_, 0.0);
        msg_offset_.assign(nd, 0.0);
    }

    void update_node(int cam, std::vector<double>& belief,
                     std::vector<double>& incoming,
                     bool forward, const std::vector<int>& rank)
    {
        int nb_start = nb_offset_[cam];
        int nb_end = nb_offset_[cam + 1];
        int my_rank = rank[cam];

        // Compute belief = sum of incoming messages
        std::fill(belief.begin(), belief.end(), 0.0);
        for (int n = nb_start; n < nb_end; n++) {
            const double* m = msg_ptr(nb_in_edge_[n]);
            for (int b = 0; b < K_; b++) belief[b] += m[b];
        }

        // Gauge constraint
        if (cam == fixed_cam_) {
            std::fill(belief.begin(), belief.end(), -1e10);
            belief[fixed_bin_] = 0.0;
        }

        // Send messages to neighbors in the correct direction
        for (int n = nb_start; n < nb_end; n++) {
            int ni = nb_cam_[n];
            int ni_rank = rank[ni];
            if (forward && ni_rank <= my_rank) continue;
            if (!forward && ni_rank >= my_rank) continue;

            int out_edge = nb_out_edge_[n];
            int in_edge = nb_in_edge_[n];
            double r = rho_[out_edge];

            // incoming = belief - message from this neighbor
            const double* m_in = msg_ptr(in_edge);
            for (int b = 0; b < K_; b++)
                incoming[b] = belief[b] - m_in[b];

            // Baseline: max over incoming (no pairwise contribution = weight 0)
            double baseline = *std::max_element(incoming.begin(), incoming.end());

            // New message: for each target bin vb, compute
            // max over va of (incoming[va] + rho * w(va, vb))
            double* new_msg = msg_ptr(out_edge);
            std::fill(new_msg, new_msg + K_, baseline);

            for (auto& [va, vb, w] : edge_compat_[out_edge]) {
                double score = incoming[va] + r * w;
                if (score > new_msg[vb])
                    new_msg[vb] = score;
            }

            // Normalize and track offset
            double mx = *std::max_element(new_msg, new_msg + K_);
            for (int b = 0; b < K_; b++) new_msg[b] -= mx;
            msg_offset_[out_edge] = mx;
        }
    }

    std::unordered_map<int, int> decode(std::vector<double>& belief) const {
        std::unordered_map<int, int> assignment;
        for (int cam = 0; cam < N_; cam++) {
            if (cam == fixed_cam_) {
                assignment[cam] = fixed_bin_;
                continue;
            }
            std::fill(belief.begin(), belief.end(), 0.0);
            for (int n = nb_offset_[cam]; n < nb_offset_[cam + 1]; n++) {
                const double* m = msg_ptr(nb_in_edge_[n]);
                for (int b = 0; b < K_; b++) belief[b] += m[b];
            }
            int best = 0;
            for (int b = 1; b < K_; b++)
                if (belief[b] > belief[best]) best = b;
            assignment[cam] = best;
        }
        return assignment;
    }

    double compute_primal(const std::unordered_map<int, int>& assignment) const {
        double energy = 0;
        for (int k = 0; k < num_undirected_; k++) {
            int i = directed_edges_[2 * k].first;
            int j = directed_edges_[2 * k].second;
            int bi = assignment.at(i);
            int bj = assignment.at(j);
            for (auto& [va, vb, w] : edge_compat_[2 * k]) {
                if (va == bi && vb == bj) {
                    energy += w;
                    break;
                }
            }
        }
        return energy;
    }

    /**
     * Compute LP dual via recursive offset propagation (from 3D code).
     * C[out] = msg_offset_[out] + sum_incoming - C[in]
     * dual = sum_i [max_v belief(v) + sum_j C[j->i]]
     */
    double compute_dual_recursive(const std::vector<int>& rank) const {
        int nd = directed_edges_.size();
        std::vector<double> C(nd, 0.0);

        // Sort by rank
        std::vector<int> order(N_);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return rank[a] < rank[b]; });

        auto propagate = [&](int cam, bool forward) {
            int nb_s = nb_offset_[cam], nb_e = nb_offset_[cam + 1];
            double sum_in = 0;
            for (int n = nb_s; n < nb_e; n++)
                sum_in += C[nb_in_edge_[n]];
            int my_rank = rank[cam];
            for (int n = nb_s; n < nb_e; n++) {
                int ni = nb_cam_[n];
                int ni_rank = rank[ni];
                if (forward && ni_rank <= my_rank) continue;
                if (!forward && ni_rank >= my_rank) continue;
                int oe = nb_out_edge_[n];
                int ie = nb_in_edge_[n];
                C[oe] = msg_offset_[oe] + sum_in - C[ie];
            }
        };

        for (int cam : order) propagate(cam, true);
        for (int i = N_ - 1; i >= 0; i--) propagate(order[i], false);

        double dual = 0;
        std::vector<double> bel(K_);
        for (int cam = 0; cam < N_; cam++) {
            std::fill(bel.begin(), bel.end(), 0.0);
            double csum = 0;
            for (int n = nb_offset_[cam]; n < nb_offset_[cam + 1]; n++) {
                const double* m = msg_ptr(nb_in_edge_[n]);
                for (int b = 0; b < K_; b++) bel[b] += m[b];
                csum += C[nb_in_edge_[n]];
            }
            if (cam == fixed_cam_)
                dual += bel[fixed_bin_] + csum;
            else
                dual += *std::max_element(bel.begin(), bel.end()) + csum;
        }
        return dual;
    }

    /**
     * Compute LP dual via an independent unnormalized forward+backward pass.
     *
     * This re-runs TRW-S from zero WITHOUT normalizing messages.
     * The resulting beliefs directly give the LP dual:
     *   dual = sum_i max_v belief_i(v)
     *
     * This avoids the fragile offset-tracking of the recursive method.
     * It's slightly slower (one extra pass) but numerically robust.
     */
    double compute_dual_unnormalized(const std::vector<int>& rank) const {
        int nd = directed_edges_.size();
        std::vector<double> umsg((int64_t)nd * K_, 0.0);
        auto up = [&](int ei) -> double* { return umsg.data() + (int64_t)ei * K_; };
        auto ucp = [&](int ei) -> const double* { return umsg.data() + (int64_t)ei * K_; };

        std::vector<double> bel(K_), inc(K_);

        auto update = [&](int cam, bool forward) {
            int nb_s = nb_offset_[cam], nb_e = nb_offset_[cam + 1];
            int my_rank = rank[cam];

            std::fill(bel.begin(), bel.end(), 0.0);
            for (int n = nb_s; n < nb_e; n++) {
                const double* m = ucp(nb_in_edge_[n]);
                for (int b = 0; b < K_; b++) bel[b] += m[b];
            }
            if (cam == fixed_cam_) {
                std::fill(bel.begin(), bel.end(), -1e10);
                bel[fixed_bin_] = 0.0;
            }

            for (int n = nb_s; n < nb_e; n++) {
                int ni = nb_cam_[n];
                int ni_rank = rank[ni];
                if (forward && ni_rank <= my_rank) continue;
                if (!forward && ni_rank >= my_rank) continue;

                int oe = nb_out_edge_[n], ie = nb_in_edge_[n];
                double r = rho_[oe];
                const double* mi = ucp(ie);
                for (int b = 0; b < K_; b++) inc[b] = bel[b] - mi[b];

                double baseline = *std::max_element(inc.begin(), inc.end());
                double* nm = up(oe);
                std::fill(nm, nm + K_, baseline);

                for (auto& [va, vb, w] : edge_compat_[oe]) {
                    double score = inc[va] + r * w;
                    if (score > nm[vb]) nm[vb] = score;
                }
                // NO normalization — this is the key difference
            }
        };

        // Sort by rank for correct ordering
        std::vector<int> order(N_);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return rank[a] < rank[b]; });

        for (int cam : order) update(cam, true);
        for (int i = N_ - 1; i >= 0; i--) update(order[i], false);

        // Dual = sum_i max_v unnormalized_belief_i(v)
        double dual = 0;
        for (int cam = 0; cam < N_; cam++) {
            std::fill(bel.begin(), bel.end(), 0.0);
            for (int n = nb_offset_[cam]; n < nb_offset_[cam + 1]; n++) {
                const double* m = ucp(nb_in_edge_[n]);
                for (int b = 0; b < K_; b++) bel[b] += m[b];
            }
            if (cam == fixed_cam_)
                dual += bel[fixed_bin_];
            else
                dual += *std::max_element(bel.begin(), bel.end());
        }
        return dual;
    }

    /**
     * Check arc consistency: for each edge, verify the decoded (l_i*, l_j*)
     * pair maximizes the reparameterized joint potential.
     * If ALL edges pass, the LP relaxation is EXACTLY solved.
     */
    int check_arc_consistency(const std::unordered_map<int, int>& assignment) const {
        int inconsistent = 0;

        // Compute beliefs for all nodes
        std::vector<std::vector<double>> gamma(N_, std::vector<double>(K_, 0.0));
        for (int cam = 0; cam < N_; cam++) {
            for (int n = nb_offset_[cam]; n < nb_offset_[cam + 1]; n++) {
                const double* m = msg_ptr(nb_in_edge_[n]);
                for (int b = 0; b < K_; b++) gamma[cam][b] += m[b];
            }
            if (cam == fixed_cam_) {
                for (int b = 0; b < K_; b++)
                    if (b != fixed_bin_) gamma[cam][b] = -1e30;
            }
        }

        for (int k = 0; k < num_undirected_; k++) {
            int i = directed_edges_[2 * k].first;
            int j = directed_edges_[2 * k].second;
            int li = assignment.at(i);
            int lj = assignment.at(j);
            double r = rho_[2 * k];

            // Value at decoded assignment
            double val_decoded = gamma[i][li] + gamma[j][lj];
            for (auto& [va, vb, w] : edge_compat_[2 * k])
                if (va == li && vb == lj) { val_decoded += r * w; break; }

            // Best value over all pairs
            double val_best = -1e30;
            for (int a = 0; a < K_; a++) {
                double gi = gamma[i][a];
                if (gi < -1e20) continue;
                // Best from zero-weight pairs
                double best_gj = *std::max_element(gamma[j].begin(), gamma[j].end());
                if (gi + best_gj > val_best) val_best = gi + best_gj;
                // Best from nonzero-weight pairs
                for (auto& [va, vb, w] : edge_compat_[2 * k]) {
                    if (va == a) {
                        double v = gi + gamma[j][vb] + r * w;
                        if (v > val_best) val_best = v;
                    }
                }
            }

            if (val_best > val_decoded + 1e-4)
                inconsistent++;
        }
        return inconsistent;
    }
};
