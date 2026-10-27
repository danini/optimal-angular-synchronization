// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include <Eigen/Core>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <vector>
#include <unordered_map>
#include <set>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <queue>

/**
 * IRLS solver for 1D rotation averaging on S^1.
 *
 * 1 DOF per node (angle). Residual: angle_wrap(theta_j - theta_i - measured_ij).
 * Two phases: L1 via ADMM, then Geman-McClure IRLS.
 */

namespace irls1d {

inline double angle_wrap(double a) {
    a = std::fmod(a + M_PI, 2.0 * M_PI);
    if (a < 0) a += 2.0 * M_PI;
    return a - M_PI;
}

inline double circ_dist(double a, double b) {
    double d = std::fmod(std::abs(a - b), 2.0 * M_PI);
    return std::min(d, 2.0 * M_PI - d);
}

struct IRLS1DOptions {
    int max_l1_iterations = 5;
    int max_irls_iterations = 100;
    double irls_convergence_threshold = 1e-4;
    double sigma_rad = 5.0 * M_PI / 180.0;  // Geman-McClure sigma
    bool verbose = false;
};

struct IRLS1DResult {
    std::unordered_map<int, double> angles;  // estimated angles
    double final_cost = 0;
    int iterations = 0;
};

/**
 * BFS initialization from inlier graph.
 * Propagates angles from fixed_camera using measured relative rotations.
 */
inline std::unordered_map<int, double> bfs_init(
    int camera_number,
    const std::vector<std::pair<int,int>>& pairs,
    const std::vector<double>& rel_angles,
    int fixed_camera,
    double fixed_angle)
{
    // Build adjacency
    std::unordered_map<int, std::vector<std::pair<int, int>>> adj; // node -> [(neighbor, edge_idx)]
    for (int k = 0; k < (int)pairs.size(); k++) {
        adj[pairs[k].first].push_back({pairs[k].second, k});
        adj[pairs[k].second].push_back({pairs[k].first, k});
    }

    std::unordered_map<int, double> angles;
    angles[fixed_camera] = fixed_angle;

    std::queue<int> q;
    q.push(fixed_camera);

    while (!q.empty()) {
        int u = q.front(); q.pop();
        for (auto& [v, k] : adj[u]) {
            if (angles.count(v)) continue;
            int i = pairs[k].first, j = pairs[k].second;
            if (u == i) {
                // rel = theta_j - theta_i -> theta_j = theta_i + rel
                angles[v] = std::fmod(angles[u] + rel_angles[k] + 4 * M_PI, 2 * M_PI);
            } else {
                // rel = theta_j - theta_i -> theta_i = theta_j - rel
                angles[v] = std::fmod(angles[u] - rel_angles[k] + 4 * M_PI, 2 * M_PI);
            }
            q.push(v);
        }
    }

    return angles;
}

inline IRLS1DResult solve_irls_1d(
    int camera_number,
    const std::vector<std::pair<int,int>>& inlier_pairs,
    const std::vector<double>& inlier_rel_angles,
    const std::unordered_map<int, double>& initial_angles,
    int fixed_camera = 0,
    const IRLS1DOptions& options = IRLS1DOptions{})
{
    IRLS1DResult result;

    if (inlier_pairs.empty()) {
        for (int i = 0; i < camera_number; i++)
            result.angles[i] = 0.0;
        return result;
    }

    // Find all cameras and build index mapping
    std::vector<int> cameras;
    std::unordered_map<int, int> cam_to_idx;
    {
        std::set<int> cam_set;
        for (auto& [i, j] : inlier_pairs) {
            cam_set.insert(i);
            cam_set.insert(j);
        }
        for (int c : cam_set) cameras.push_back(c);
        std::sort(cameras.begin(), cameras.end());
        for (int idx = 0; idx < (int)cameras.size(); idx++)
            cam_to_idx[cameras[idx]] = idx;
    }

    int num_cameras = cameras.size();
    int num_edges = inlier_pairs.size();
    int num_rows = num_edges + 1; // edges + gauge

    // Initialize angle estimates
    Eigen::VectorXd theta(num_cameras);
    for (int idx = 0; idx < num_cameras; idx++) {
        int c = cameras[idx];
        auto it = initial_angles.find(c);
        theta(idx) = (it != initial_angles.end()) ? it->second : 0.0;
    }
    double fixed_theta = theta(cam_to_idx[fixed_camera]);

    // Build sparse incidence matrix A: for each edge, r = theta_j - theta_i - meas
    // A[k, idx_j] = 1, A[k, idx_i] = -1
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(num_edges * 2 + 1);

    for (int k = 0; k < num_edges; k++) {
        int idx_i = cam_to_idx[inlier_pairs[k].first];
        int idx_j = cam_to_idx[inlier_pairs[k].second];
        triplets.emplace_back(k, idx_i, -1.0);
        triplets.emplace_back(k, idx_j, 1.0);
    }
    // Gauge: fix one camera
    int gauge_row = num_edges;
    int fixed_idx = cam_to_idx[fixed_camera];
    triplets.emplace_back(gauge_row, fixed_idx, 1.0);

    Eigen::SparseMatrix<double> A(num_rows, num_cameras);
    A.setFromTriplets(triplets.begin(), triplets.end());

    // Precompute pattern for Cholesky
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
    ldlt.analyzePattern(A.transpose() * A);

    double sigma2 = options.sigma_rad * options.sigma_rad;

    Eigen::VectorXd residual(num_rows);
    Eigen::VectorXd step(num_cameras);
    Eigen::ArrayXd weights(num_rows);

    // Compute residuals
    auto compute_residuals = [&]() {
        for (int k = 0; k < num_edges; k++) {
            int idx_i = cam_to_idx[inlier_pairs[k].first];
            int idx_j = cam_to_idx[inlier_pairs[k].second];
            residual(k) = angle_wrap(theta(idx_j) - theta(idx_i) - inlier_rel_angles[k]);
        }
        residual(gauge_row) = angle_wrap(theta(fixed_idx) - fixed_theta);
    };

    auto update_angles = [&]() -> double {
        double total = 0;
        for (int idx = 0; idx < num_cameras; idx++) {
            theta(idx) -= step(idx);
            total += std::abs(step(idx));
        }
        // Wrap to [0, 2pi)
        for (int idx = 0; idx < num_cameras; idx++) {
            theta(idx) = std::fmod(theta(idx), 2.0 * M_PI);
            if (theta(idx) < 0) theta(idx) += 2.0 * M_PI;
        }
        return total / num_cameras;
    };

    // Shrinkage for ADMM
    auto shrinkage = [](const Eigen::VectorXd& a, double kappa) -> Eigen::VectorXd {
        return (a.array() - kappa).cwiseMax(0).matrix() +
               (a.array() + kappa).cwiseMin(0).matrix();
    };

    // Phase 1: L1 via ADMM
    if (options.max_l1_iterations > 0) {
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> admm_llt;
        admm_llt.compute(A.transpose() * A);
        if (admm_llt.info() != Eigen::Success) goto irls_phase;

        compute_residuals();
        int admm_max_inner = 10;

        for (int outer = 0; outer < options.max_l1_iterations; outer++) {
            const double rho = 1.0;
            const double alpha = 1.0;
            const double abs_tol = 1e-4;
            const double rel_tol = 1e-2;

            const Eigen::VectorXd& b = residual;
            Eigen::VectorXd z = Eigen::VectorXd::Zero(num_rows);
            Eigen::VectorXd z_old(num_rows);
            Eigen::VectorXd u = Eigen::VectorXd::Zero(num_rows);
            Eigen::VectorXd Ax(num_rows);
            Eigen::VectorXd Ax_hat(num_rows);
            step.setZero();

            for (int inner = 0; inner < admm_max_inner; inner++) {
                step = admm_llt.solve(A.transpose() * (b + z - u));
                Ax.noalias() = A * step;
                Ax_hat.noalias() = alpha * Ax + (1.0 - alpha) * (z + b);

                std::swap(z, z_old);
                z = shrinkage(Ax_hat - b + u, 1.0 / rho);
                u += Ax_hat - z - b;

                double r_norm = (Ax - z - b).norm();
                double s_norm = (-rho * A.transpose() * (z - z_old)).norm();
                double eps_pri = std::sqrt((double)num_rows) * abs_tol +
                    rel_tol * std::max(b.norm(), std::max(Ax.norm(), z.norm()));
                double eps_dual = std::sqrt((double)num_cameras) * abs_tol +
                    rel_tol * (rho * A.transpose() * u).norm();

                if (r_norm < eps_pri && s_norm < eps_dual) break;
            }

            if (step.array().isNaN().any()) break;
            double avg_step = update_angles();
            compute_residuals();

            if (avg_step < options.irls_convergence_threshold) break;
            admm_max_inner = std::min(admm_max_inner * 2, 100);
        }
    }

    // Phase 2: Geman-McClure IRLS
    irls_phase:
    for (int iter = 0; iter < options.max_irls_iterations; iter++) {
        compute_residuals();

        // Geman-McClure weights: w = sigma^2 / (r^2 + sigma^2)^2
        for (int k = 0; k < num_edges; k++) {
            double r2 = residual(k) * residual(k);
            double tmp = r2 + sigma2;
            weights(k) = sigma2 / (tmp * tmp);
        }
        weights(gauge_row) = 1.0;

        // Weighted least squares: (A^T W A) step = A^T W residual
        Eigen::SparseMatrix<double> AtW = A.transpose() * weights.matrix().asDiagonal();
        ldlt.factorize(AtW * A);
        if (ldlt.info() != Eigen::Success) {
            if (options.verbose)
                std::cerr << "IRLS1D: Cholesky factorization failed" << std::endl;
            break;
        }
        step = ldlt.solve(AtW * residual);

        double avg_step = update_angles();
        result.iterations = iter + 1;
        if (avg_step < options.irls_convergence_threshold) break;
    }

    // Extract final angles
    for (int idx = 0; idx < num_cameras; idx++) {
        result.angles[cameras[idx]] = theta(idx);
    }
    // Isolated cameras
    for (int i = 0; i < camera_number; i++) {
        if (result.angles.find(i) == result.angles.end())
            result.angles[i] = 0.0;
    }

    return result;
}

} // namespace irls1d
