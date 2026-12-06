// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace optrot1d {

// The coarse objective is circulant: an edge depends only on (l_j-l_i) mod K.
// Store K values per edge, rather than K copies of every nonzero value.
class CircularMRF {
public:
    struct Neighbor { int node, edge; bool forward; };
    int n, k;
    std::vector<std::pair<int, int>> edges;
    std::vector<std::vector<double>> weights;
    std::vector<std::vector<std::pair<int, double>>> support;
    std::vector<std::vector<Neighbor>> adjacency;

    CircularMRF(int num_nodes, int num_bins,
                const std::vector<std::pair<int, int>>& pairs,
                const std::vector<double>& angles, double radius, double sigma)
        : n(num_nodes), k(num_bins), edges(pairs), weights(pairs.size()),
          support(pairs.size()), adjacency(num_nodes) {
        if (n < 1 || k < 1 || angles.size() != edges.size() ||
            !std::isfinite(radius) || radius <= 0 ||
            !std::isfinite(sigma) || sigma <= 0)
            throw std::invalid_argument("invalid circular MRF parameters");
        const double tau = 2.0 * std::acos(-1.0);
        for (int e = 0; e < static_cast<int>(edges.size()); ++e) {
            const auto [i, j] = edges[e];
            if (i < 0 || j < 0 || i >= n || j >= n || i == j ||
                !std::isfinite(angles[e]))
                throw std::invalid_argument("invalid circular MRF edge");
            weights[e].resize(k);
            for (int d = 0; d < k; ++d) {
                double residual = std::abs(std::remainder(tau * d / k - angles[e], tau));
                double w = residual < radius ? std::exp(-0.5 * std::pow(residual / sigma, 2)) : 0.0;
                weights[e][d] = w;
                if (w > 0) support[e].emplace_back(d, w);
            }
            adjacency[i].push_back({j, e, true});
            adjacency[j].push_back({i, e, false});
        }
    }

    double weight(int edge, int a, int b) const {
        int d = b - a;
        if (d < 0) d += k;
        return weights[edge][d];
    }

    double energy(const std::vector<int>& labels) const {
        long double value = 0;
        for (int e = 0; e < static_cast<int>(edges.size()); ++e)
            value += weight(e, labels[edges[e].first], labels[edges[e].second]);
        return value;
    }

    void conditional_scores(int node, const std::vector<int>& labels,
                            std::vector<double>& scores) const {
        scores.assign(k, 0.0);
        for (const auto& nb : adjacency[node]) {
            int other = labels[nb.node];
            for (auto [delta, w] : support[nb.edge]) {
                int a = nb.forward ? other - delta : other + delta;
                if (a < 0) a += k;
                if (a >= k) a -= k;
                scores[a] += w;
            }
        }
    }
};

} // namespace optrot1d
