// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include "graph_cut_solver.h"
#include "trws_solver_1d.h"
#include "icm_solver_1d.h"
#include "bnb_solver_1d.h"
#include "irls_solver_1d.h"
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <chrono>
#include <queue>
#include <set>

/**
 * 1D Rotation Averaging on S^1.
 *
 * Each node has an unknown angle theta_i in [0, 2*pi).
 * Each edge (i,j) has a measured relative angle theta_ij ~ theta_j - theta_i (mod 2*pi).
 *
 * Objective (maximum consensus):
 *   max_{theta_i} sum_{(i,j)} w(d_circ(theta_ij, theta_j - theta_i))
 *
 * Algorithm (see the paper for details):
 *   1. Discretize [0, 2*pi) into K bins and build a pairwise MRF with a
 *      truncated Gaussian consensus potential. Multi-start ICM gives a strong
 *      primal; the message reparameterization gives a valid dual bound.
 *   2. Branch-and-bound over all circular differences uses triangle factors,
 *      conditional dual bounds, and exact propagation of fixed differences.
 *      The returned certificate concerns the full coarse grid only.
 *   3. Coarse-to-fine binary graph-cut refinement: L levels of binary
 *      subdivision inside the selected bins (exact when supermodular).
 *   4. Classify inliers and refine with circular L1-ADMM + Geman-McClure IRLS
 *      on the inlier subgraph.
 */

struct RotAvg1DResult {
    std::unordered_map<int, double> angles;
    std::vector<bool> inlier_mask;
    std::vector<double> edge_errors;
    double time_icm_ms = 0;
    double time_bnb_ms = 0;
    double time_graphcut_ms = 0;
    double time_classify_ms = 0;
    double time_irls_ms = 0;
    double energy = 0;
    double upper_bound = std::numeric_limits<double>::infinity();
    double absolute_gap = std::numeric_limits<double>::infinity();
    bool certified_optimal = false;
    bool certified_within_tolerance = false;
    double relative_gap = std::numeric_limits<double>::infinity();
    double relative_gap_tolerance = .01;
    std::string termination = "not_run";
    std::vector<int> coarse_labels;
    int num_levels_solved = 0;
    long long bnb_nodes = 0;
};

namespace rot1d {

inline double circ_dist(double a, double b) {
    double d = std::fmod(std::abs(a - b), 2.0 * M_PI);
    return std::min(d, 2.0 * M_PI - d);
}

inline double angle_wrap(double a) {
    a = std::fmod(a + M_PI, 2.0 * M_PI);
    if (a < 0) a += 2.0 * M_PI;
    return a - M_PI;
}

inline double angle_mod(double a) {
    a = std::fmod(a, 2.0 * M_PI);
    if (a < 0) a += 2.0 * M_PI;
    return a;
}

inline double interval_width(double lo, double hi) {
    double w = hi - lo;
    if (w < 0) w += 2.0 * M_PI;
    return w;
}

inline double interval_mid(double lo, double hi) {
    double w = interval_width(lo, hi);
    return angle_mod(lo + w / 2.0);
}

inline double interval_center(double lo, double hi) {
    return interval_mid(lo, hi);
}

inline bool in_left_half(double a, double lo, double hi) {
    double mid = interval_mid(lo, hi);
    a = angle_mod(a);
    lo = angle_mod(lo);
    mid = angle_mod(mid);
    if (lo <= mid) return a >= lo && a < mid;
    return a >= lo || a < mid;
}

inline void get_half_interval(double lo, double hi, int label,
                               double& out_lo, double& out_hi) {
    double mid = interval_mid(lo, hi);
    if (label == 0) { out_lo = lo; out_hi = mid; }
    else { out_lo = mid; out_hi = hi; }
}

inline double compute_gaussian_potential(
    double lo_i, double hi_i,
    double lo_j, double hi_j,
    double meas,
    double sigma,
    double search_threshold,
    int num_samples)
{
    double width_i = interval_width(lo_i, hi_i);
    double width_j = interval_width(lo_j, hi_j);
    if (width_i < 1e-12 || width_j < 1e-12) return 0.0;

    double sigma2_inv = 1.0 / (2.0 * sigma * sigma);
    double total = 0.0;
    double dt_i = width_i / num_samples;
    double dt_j = width_j / num_samples;

    for (int si = 0; si < num_samples; si++) {
        double theta_i = angle_mod(lo_i + (si + 0.5) * dt_i);
        for (int sj = 0; sj < num_samples; sj++) {
            double theta_j = angle_mod(lo_j + (sj + 0.5) * dt_j);
            double predicted = angle_mod(theta_j - theta_i);
            double d = circ_dist(predicted, meas);
            if (d < search_threshold) {
                total += std::exp(-d * d * sigma2_inv);
            }
        }
    }
    return total / (num_samples * num_samples);
}

inline void bridge_components(
    int camera_number,
    const std::vector<std::pair<int,int>>& pairs,
    const std::vector<double>& rel_angles,
    std::vector<bool>& inlier_mask,
    const std::vector<double>& edge_errors)
{
    std::unordered_map<int, std::vector<int>> adj;
    std::unordered_set<int> all_cameras;
    for (int k = 0; k < (int)pairs.size(); k++) {
        all_cameras.insert(pairs[k].first);
        all_cameras.insert(pairs[k].second);
        if (!inlier_mask[k]) continue;
        adj[pairs[k].first].push_back(pairs[k].second);
        adj[pairs[k].second].push_back(pairs[k].first);
    }

    std::unordered_map<int, int> component;
    int num_components = 0;
    for (int cam : all_cameras) {
        if (component.count(cam)) continue;
        int comp_id = num_components++;
        std::queue<int> q;
        q.push(cam);
        component[cam] = comp_id;
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (int v : adj[u]) {
                if (!component.count(v)) {
                    component[v] = comp_id;
                    q.push(v);
                }
            }
        }
    }
    if (num_components <= 1) return;

    while (true) {
        int best_k = -1;
        double best_err = 1e18;
        for (int k = 0; k < (int)pairs.size(); k++) {
            if (inlier_mask[k]) continue;
            int ci = component[pairs[k].first];
            int cj = component[pairs[k].second];
            if (ci == cj) continue;
            if (edge_errors[k] < best_err) {
                best_err = edge_errors[k];
                best_k = k;
            }
        }
        if (best_k < 0) break;
        inlier_mask[best_k] = true;
        int ci = component[pairs[best_k].first];
        int cj = component[pairs[best_k].second];
        for (auto& [cam, comp] : component)
            if (comp == cj) comp = ci;
        std::set<int> remaining;
        for (auto& [cam, comp] : component) remaining.insert(comp);
        if (remaining.size() <= 1) break;
    }
}

} // namespace rot1d

inline void refine_coarse_labels(
    RotAvg1DResult& result, const std::vector<std::pair<int,int>>& pairs,
    const std::vector<double>& rel_angles, int initial_bits, int num_levels,
    double inlier_threshold_rad, double classification_threshold_rad,
    bool do_bridge_components, bool use_irls, bool use_l1, bool verbose, int num_threads);

/**
 * Main entry point: 1D rotation averaging.
 *
 * Phase 1: ICM + TRW-S on the K-label discretization (primal / dual)
 *          followed by branch-and-bound if the gap is not yet closed
 * Phase 2: Binary graph-cut refinement
 * Phase 3: Inlier classification
 * Phase 4: IRLS refinement on the inliers
 */
inline RotAvg1DResult solve_1d_rotation_averaging(
    int camera_number,
    const std::vector<std::pair<int,int>>& pairs,
    const std::vector<double>& rel_angles,
    double inlier_threshold_deg = 5.0,
    int num_levels = 12,
    // Three decoupled knobs; a negative / zero value means "default":
    //   initial_bits_override: if > 0, K = 2^initial_bits_override (coarse
    //                          grid); default K = 64, independent of tau
    //   sigma_deg:             Gaussian kernel std in degrees (auto = inlier_threshold_deg)
    //   classification_threshold_deg: inlier/outlier cutoff for the returned mask
    //                          (auto = 3 * inlier_threshold_deg)
    double sigma_deg = -1.0,
    double classification_threshold_deg = -1,
    bool do_bridge_components = true,
    bool use_irls = true,
    bool use_l1 = true,
    bool verbose = true,
    bool skip_bnb = false,
    int initial_bits_override = -1,
    double bnb_time_budget_s = 10.0,
    long long bnb_max_nodes = 5000000,
    // Threads for the parallel stages (branch-and-bound, graph-cut
    // potentials); <= 0 uses the OpenMP default (OMP_NUM_THREADS, else all cores).
    int num_threads = 0,
    double relative_gap_tolerance = .01,
    bool polish_coarse = false)
{
    using Clock = std::chrono::high_resolution_clock;
    RotAvg1DResult result;
    if (!std::isfinite(relative_gap_tolerance) || relative_gap_tolerance < 0 || relative_gap_tolerance >= 1)
        throw std::invalid_argument("relative_gap_tolerance must be in [0, 1)");
    result.relative_gap_tolerance = relative_gap_tolerance;

    double inlier_threshold_rad = inlier_threshold_deg * M_PI / 180.0;

    double classification_threshold_rad;
    if (classification_threshold_deg < 0)
        classification_threshold_rad = inlier_threshold_rad * 3.0;
    else
        classification_threshold_rad = classification_threshold_deg * M_PI / 180.0;

    int N = camera_number;
    int E = pairs.size();

    // #1 GRID SIZE (independent of the threshold):
    // K = 2^initial_bits_override if given (>0), otherwise the paper's
    // default K = 64. Proposition 1 (no inlier loses its weight) needs
    // tau + bin_width <= search_rad, i.e. bin_width <= 2 tau for sigma = tau.
    int initial_bits = initial_bits_override > 0 ? initial_bits_override : 6;
    int K = 1 << initial_bits;
    double bin_width = 2.0 * M_PI / K;
    double voxel_radius = bin_width / 2.0;

    // #2 GAUSSIAN KERNEL (independent):
    // sigma_deg > 0 overrides; otherwise sigma = inlier_threshold (tau).
    double sigma_rad;
    if (sigma_deg > 0) {
        sigma_rad = sigma_deg * M_PI / 180.0;
    } else {
        sigma_rad = inlier_threshold_rad;
    }
    // search_rad: where the kernel effectively truncates. Tie to sigma, but
    // don't go below bin_width (would misalign discretization with kernel).
    double search_rad = std::max(bin_width, 3.0 * sigma_rad);

    if (verbose) {
        std::cout << "[1D-RotAvg] " << N << " cameras, " << E << " edges" << std::endl;
        std::cout << "  K=" << K << " bins (" << bin_width * 180.0 / M_PI << " deg)"
                  << ", search=" << search_rad * 180.0 / M_PI << " deg"
                  << ", sigma=" << sigma_rad * 180.0 / M_PI << " deg"
                  << ", mask_cutoff=" << classification_threshold_rad * 180.0 / M_PI << " deg"
                  << std::endl;
    }

    // ================================================================
    // Phase 1: multi-start ICM and message passing. The dual is evaluated
    // from the reparameterized factors. A verified full-grid bound can stop
    // search at the requested relative gap (or absolute gap <= 1e-6).
    // ================================================================
    auto t0 = Clock::now();

    int fixed_bin = 0;

    // Continuous spanning-tree integration as an ICM warm start. Integrating
    // the measurements in continuous space before binning avoids the
    // per-step bin-rounding random walk of the bin-space greedy init, which
    // accumulates unbounded drift on long odometry-style chains.
    std::vector<int> tree_init(N, 0);
    {
        std::vector<std::vector<std::pair<int, double>>> nb(N);
        for (int e = 0; e < E; e++) {
            int i = pairs[e].first, j = pairs[e].second;
            if (i < 0 || i >= N || j < 0 || j >= N) continue;
            nb[i].push_back({j, rel_angles[e]});
            nb[j].push_back({i, -rel_angles[e]});
        }
        std::vector<double> theta(N, 0.0);
        std::vector<bool> seen(N, false);
        std::queue<int> q;
        q.push(0); seen[0] = true;
        while (!q.empty()) {
            int u = q.front(); q.pop();
            for (auto& [v, d] : nb[u]) {
                if (seen[v]) continue;
                seen[v] = true;
                theta[v] = rot1d::angle_mod(theta[u] + d);
                q.push(v);
            }
        }
        for (int i = 0; i < N; i++)
            tree_init[i] = std::min(K - 1, (int)(rot1d::angle_mod(theta[i]) / bin_width));
    }

    // ICM for strong primal
    ICM1DSolver icm_solver(N, K, pairs, rel_angles,
        search_rad, sigma_rad, 100, 0, fixed_bin, false);
    int num_restarts = std::max(20, std::min(200, E));
    auto icm_result = icm_solver.solve(num_restarts, &tree_init);

    // Message passing supplies another primal and a valid factor bound
    TRWS1DSolver trws_solver(N, K, pairs, rel_angles,
        search_rad, sigma_rad, 100, 0, fixed_bin, false);
    auto trws_result = trws_solver.solve(3);

    // Best primal from either solver
    double primal = icm_result.energy;
    std::unordered_map<int, int> best_assignment = icm_result.assignment;
    if (trws_result.primal > primal) {
        primal = trws_result.primal;
        for (auto& [cam, bin] : trws_result.assignment)
            best_assignment[cam] = bin;
    }

    // Both reparameterization and per-edge bounds cover the full grid
    double per_edge_bound = trws_solver.compute_per_edge_bound();
    double dual = per_edge_bound;
    if (trws_result.dual >= primal - 1e-6 && trws_result.dual < per_edge_bound)
        dual = trws_result.dual;

    if (polish_coarse && bnb_time_budget_s > 0 &&
        !bnb::gap_within_tolerance(primal, dual, relative_gap_tolerance)) {
        std::vector<int> candidate(N);
        for (int i = 0; i < N; ++i) candidate[i] = best_assignment.at(i);
        const auto& model = icm_solver.model();
        optrot1d::polish_local_shifts(model, candidate, 0, std::min(1., .05*bnb_time_budget_s));
        const double score = model.energy(candidate);
        if (score > primal) {
            primal = score;
            for (int i = 0; i < N; ++i) best_assignment[i] = candidate[i];
        }
    }

    double gap = bnb::relative_optimality_gap(primal, dual);
    bool gap_closed = bnb::gap_within_tolerance(primal, dual, relative_gap_tolerance);

    result.upper_bound = dual;
    result.termination = dual - primal <= 1e-6 ? "optimal" : (gap_closed ? "gap_tolerance" : "skipped");

    result.time_icm_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - t0).count();
    result.energy = primal;

    if (verbose) {
        std::cout << "  Primal=" << std::fixed << std::setprecision(2) << primal
                  << " Dual=" << dual
                  << " Gap=" << std::setprecision(4) << gap
                  << (gap_closed ? " (BnB skipped)" : "")
                  << " (TRW-S dual=" << trws_result.dual << ")"
                  << " (" << result.time_icm_ms << " ms)" << std::endl;
    }

    // Otherwise, run BnB to improve the labelling
    if (!gap_closed && !skip_bnb) {
        auto t_bnb = Clock::now();
        bnb::BnBSolver bnb_solver(N, K, pairs, rel_angles,
            search_rad, sigma_rad, 0, fixed_bin, verbose, num_threads, relative_gap_tolerance);
        // Budget: bnb_time_budget_s wall-clock time, bnb_max_nodes nodes.
        // Warm-start BnB with the Phase-1 incumbent (best of ICM and TRW-S).
        auto bnb_result = bnb_solver.solve(num_restarts, bnb_max_nodes,
                                           bnb_time_budget_s,
                                           primal, &best_assignment);

        if (bnb_result.energy > primal) {
            primal = bnb_result.energy;
            best_assignment = bnb_result.assignment;
        }

        double bnb_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - t_bnb).count();
        result.time_bnb_ms = bnb_ms;
        result.energy = primal;
        result.bnb_nodes = bnb_result.nodes_explored;
        result.upper_bound = std::min(result.upper_bound, bnb_result.upper_bound);
        result.termination = bnb_result.termination;
        gap_closed = bnb_result.certified_within_tolerance;

        if (verbose) {
            std::cout << "  BnB: energy=" << primal
                      << " nodes=" << bnb_result.nodes_explored
                      << " (" << bnb_ms << " ms)" << std::endl;
        }
    }

    result.upper_bound = std::max(primal, result.upper_bound);
    result.absolute_gap = result.upper_bound - primal;
    result.certified_optimal = result.absolute_gap <= 1e-6;
    result.relative_gap = bnb::relative_optimality_gap(primal, result.upper_bound);
    result.certified_within_tolerance = bnb::gap_within_tolerance(primal, result.upper_bound,
                                                               relative_gap_tolerance);
    if (result.certified_within_tolerance)
        result.termination = result.certified_optimal ? "optimal" : "gap_tolerance";
    result.coarse_labels.resize(N);
    for (int i = 0; i < N; ++i) result.coarse_labels[i] = best_assignment.at(i);
    refine_coarse_labels(result, pairs, rel_angles, initial_bits, num_levels, inlier_threshold_rad,
                         classification_threshold_rad, do_bridge_components, use_irls, use_l1, verbose, num_threads);
    return result;
}

inline void refine_coarse_labels(
    RotAvg1DResult& result, const std::vector<std::pair<int,int>>& pairs,
    const std::vector<double>& rel_angles, int initial_bits, int num_levels,
    double inlier_threshold_rad, double classification_threshold_rad,
    bool do_bridge_components, bool use_irls, bool use_l1, bool verbose, int num_threads)
{
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point t0;
    const int N = static_cast<int>(result.coarse_labels.size());
    const int E = static_cast<int>(pairs.size());
    const double bin_width = 2.0 * M_PI / (1 << initial_bits);
    // The certificate concerns these coarse labels. Subsequent graph cuts and
    // IRLS produce different, continuous angles and do not inherit this proof.
    // Set up intervals for binary refinement
    std::vector<double> lo(N), hi(N);
    for (int i = 0; i < N; i++) {
        int bin = result.coarse_labels[i];
        lo[i] = bin * bin_width;
        hi[i] = rot1d::angle_mod((bin + 1) * bin_width);
    }

    // ================================================================
    // Phase 2: Binary graph-cut refinement
    // ================================================================
    int num_refine = std::max(0, num_levels - initial_bits);

    if (num_refine > 0) {
        t0 = Clock::now();

        double refine_sigma = inlier_threshold_rad;
        double refine_search = inlier_threshold_rad * 3.0;

        for (int level = 0; level < num_refine; level++) {
            double cur_bin_width = bin_width / std::pow(2.0, level + 1);

            int num_samples = std::max(4, std::min(32,
                (int)std::ceil(cur_bin_width / (inlier_threshold_rad * 0.25))));

            int fixed_label = rot1d::in_left_half(0.0, lo[0], hi[0]) ? 0 : 1;

            std::vector<std::array<double, 4>> pairwise(E);

            #ifdef _OPENMP
            #pragma omp parallel for schedule(dynamic) \
                num_threads(num_threads > 0 ? num_threads : omp_get_max_threads())
            #endif
            for (int k = 0; k < E; k++) {
                int i = pairs[k].first;
                int j = pairs[k].second;
                for (int li = 0; li < 2; li++) {
                    for (int lj = 0; lj < 2; lj++) {
                        double sub_lo_i, sub_hi_i, sub_lo_j, sub_hi_j;
                        rot1d::get_half_interval(lo[i], hi[i], li, sub_lo_i, sub_hi_i);
                        rot1d::get_half_interval(lo[j], hi[j], lj, sub_lo_j, sub_hi_j);
                        pairwise[k][li * 2 + lj] = rot1d::compute_gaussian_potential(
                            sub_lo_i, sub_hi_i, sub_lo_j, sub_hi_j,
                            rel_angles[k], refine_sigma, refine_search, num_samples);
                    }
                }
            }

            auto gc_result = graphcut::solve_binary_mrf(N, pairs, pairwise, 0, fixed_label);

            for (int i = 0; i < N; i++) {
                double mid = rot1d::interval_mid(lo[i], hi[i]);
                if (gc_result.labels[i] == 0) hi[i] = mid;
                else lo[i] = mid;
            }

            if (verbose && (level < 2 || level == num_refine - 1)) {
                std::cout << "  Refine " << level << ": "
                          << cur_bin_width * 180.0 / M_PI << " deg, E="
                          << gc_result.energy
                          << " (sub=" << gc_result.num_submodular
                          << " nsub=" << gc_result.num_non_submodular << ")"
                          << std::endl;
            }
        }

        result.time_graphcut_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - t0).count();
        result.num_levels_solved = initial_bits + num_refine;
    } else {
        result.num_levels_solved = initial_bits;
    }

    // Final angles
    std::vector<double> angles(N);
    for (int i = 0; i < N; i++)
        angles[i] = rot1d::interval_center(lo[i], hi[i]);

    // ================================================================
    // Phase 3: Inlier classification
    // ================================================================
    t0 = Clock::now();
    result.inlier_mask.resize(E);
    result.edge_errors.resize(E);
    for (int k = 0; k < E; k++) {
        int i = pairs[k].first, j = pairs[k].second;
        double predicted = rot1d::angle_mod(angles[j] - angles[i]);
        double err = rot1d::circ_dist(predicted, rel_angles[k]);
        result.edge_errors[k] = err;
        result.inlier_mask[k] = (err < classification_threshold_rad);
    }
    int n_inliers = 0;
    for (bool b : result.inlier_mask) if (b) n_inliers++;
    result.time_classify_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - t0).count();
    if (verbose)
        std::cout << "  Classified " << n_inliers << "/" << E << " inliers" << std::endl;

    // ================================================================
    // Phase 4: Bridge + IRLS
    // ================================================================
    if (do_bridge_components) {
        int old = n_inliers;
        rot1d::bridge_components(N, pairs, rel_angles,
                                  result.inlier_mask, result.edge_errors);
        n_inliers = 0;
        for (bool b : result.inlier_mask) if (b) n_inliers++;
        if (verbose && n_inliers > old)
            std::cout << "  Bridged: +" << (n_inliers - old) << " edges" << std::endl;
    }

    if (use_irls) {
        t0 = Clock::now();
        std::vector<std::pair<int,int>> inlier_pairs;
        std::vector<double> inlier_rel;
        for (int k = 0; k < E; k++) {
            if (!result.inlier_mask[k]) continue;
            inlier_pairs.push_back(pairs[k]);
            inlier_rel.push_back(rel_angles[k]);
        }
        auto init = irls1d::bfs_init(N, inlier_pairs, inlier_rel, 0, angles[0]);
        irls1d::IRLS1DOptions opts;
        opts.verbose = false;
        opts.sigma_rad = inlier_threshold_rad;
        opts.max_l1_iterations = use_l1 ? 5 : 0;
        auto irls_result = irls1d::solve_irls_1d(
            N, inlier_pairs, inlier_rel, init, 0, opts);
        for (auto& [cam, angle] : irls_result.angles)
            result.angles[cam] = angle;
        for (int k = 0; k < E; k++) {
            int i = pairs[k].first, j = pairs[k].second;
            double predicted = rot1d::angle_mod(result.angles[j] - result.angles[i]);
            result.edge_errors[k] = rot1d::circ_dist(predicted, rel_angles[k]);
        }
        result.time_irls_ms = std::chrono::duration<double, std::milli>(
            Clock::now() - t0).count();
        if (verbose)
            std::cout << "  IRLS: " << irls_result.iterations << " iters ("
                      << result.time_irls_ms << " ms)" << std::endl;
    } else {
        for (int i = 0; i < N; i++) result.angles[i] = angles[i];
    }

    if (verbose) {
        double total = result.time_icm_ms + result.time_bnb_ms +
                       result.time_graphcut_ms + result.time_classify_ms +
                       result.time_irls_ms;
        std::cout << "  Total: " << total << " ms" << std::endl;
    }
}


inline RotAvg1DResult solve_1d_irls_only(
    int camera_number,
    const std::vector<std::pair<int,int>>& pairs,
    const std::vector<double>& rel_angles,
    double sigma_deg = 5.0,
    bool use_l1 = true,
    bool verbose = true)
{
    using Clock = std::chrono::high_resolution_clock;
    RotAvg1DResult result;
    auto t0 = Clock::now();
    auto init = irls1d::bfs_init(camera_number, pairs, rel_angles, 0, 0.0);
    irls1d::IRLS1DOptions opts;
    opts.sigma_rad = sigma_deg * M_PI / 180.0;
    opts.max_l1_iterations = use_l1 ? 5 : 0;
    opts.verbose = verbose;
    auto irls_result = irls1d::solve_irls_1d(
        camera_number, pairs, rel_angles, init, 0, opts);
    result.angles = irls_result.angles;
    result.time_irls_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - t0).count();
    int E = pairs.size();
    result.inlier_mask.resize(E, true);
    result.edge_errors.resize(E);
    for (int k = 0; k < E; k++) {
        int i = pairs[k].first, j = pairs[k].second;
        double predicted = rot1d::angle_mod(result.angles[j] - result.angles[i]);
        result.edge_errors[k] = rot1d::circ_dist(predicted, rel_angles[k]);
    }
    if (verbose)
        std::cout << "[IRLS-only] " << irls_result.iterations
                  << " iters (" << result.time_irls_ms << " ms)" << std::endl;
    return result;
}
