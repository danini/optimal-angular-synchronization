// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once
#include "circular_mrf.h"
#include <array>
#include <chrono>
#include <limits>
#include <queue>
#include <unordered_map>

namespace optrot1d {

// Dinic flow for binary fusion. The primal caller evaluates the proposed
// labeling on the original objective. Restricted certification also uses the
// accumulated flow with integer capacities checked to fit exactly in binary64.
namespace fusion_detail {
class Flow {
    struct Arc { int to, reverse; double capacity; };
    std::vector<std::vector<Arc>> graph_;
    std::vector<int> level_, next_;
    static constexpr double eps = 1e-12;
    double push(int v, int sink, double capacity) {
        if (v == sink) return capacity;
        for (int& pos = next_[v]; pos < static_cast<int>(graph_[v].size()); ++pos) {
            auto& edge = graph_[v][pos];
            if (edge.capacity <= eps || level_[edge.to] != level_[v] + 1) continue;
            double flow = push(edge.to, sink, std::min(capacity, edge.capacity));
            if (flow > eps) {
                edge.capacity -= flow;
                graph_[edge.to][edge.reverse].capacity += flow;
                return flow;
            }
        }
        return 0;
    }
public:
    explicit Flow(int n) : graph_(n), level_(n), next_(n) {}
    void add(int i, int j, double forward, double reverse = 0) {
        graph_[i].push_back({j, static_cast<int>(graph_[j].size()), forward});
        graph_[j].push_back({i, static_cast<int>(graph_[i].size()) - 1, reverse});
    }
    std::vector<bool> cut(int source, int sink, double* total_flow = nullptr) {
        double total = 0.;
        for (;;) {
            std::fill(level_.begin(), level_.end(), -1);
            std::queue<int> queue; queue.push(source); level_[source] = 0;
            while (!queue.empty()) {
                int v = queue.front(); queue.pop();
                for (const auto& edge : graph_[v])
                    if (edge.capacity > eps && level_[edge.to] < 0) {
                        level_[edge.to] = level_[v] + 1; queue.push(edge.to);
                    }
            }
            if (level_[sink] < 0) break;
            std::fill(next_.begin(), next_.end(), 0);
            for (;;) {
                const double value = push(source, sink, std::numeric_limits<double>::max());
                if (value <= eps) break;
                total += value;
            }
        }
        std::vector<bool> source_side(graph_.size());
        for (int v = 0; v < static_cast<int>(graph_.size()); ++v) source_side[v] = level_[v] >= 0;
        if (total_flow) *total_flow = total;
        return source_side;
    }
};
} // namespace fusion_detail

inline std::vector<int> fuse(const CircularMRF& model, const std::vector<int>& current,
                             const std::vector<int>& proposal, int fixed) {
    int n = model.n, source = 2 * n, sink = source + 1;
    fusion_detail::Flow flow(2 * n + 2);
    std::vector<double> unary(2 * n, 0);
    double hard = 1;
    auto term = [&](int i, int j, double c00, double c01, double c10, double c11) {
        double w = std::max(0.0, (c01 + c10 - c00 - c11) / 2);
        unary[i] += c10 - c00 - w;
        unary[j] += c01 - c00 - w;
        if (w > 0) flow.add(i, j, w, w);
        hard += 2 * w;
    };
    for (int e = 0; e < static_cast<int>(model.edges.size()); ++e) {
        auto [i, j] = model.edges[e];
        double a = -0.5 * model.weight(e, current[i], current[j]);
        double b = -0.5 * model.weight(e, current[i], proposal[j]);
        double c = -0.5 * model.weight(e, proposal[i], current[j]);
        double d = -0.5 * model.weight(e, proposal[i], proposal[j]);
        if (a + d <= b + c) {
            term(i, j, a, b, c, d);
            term(i + n, j + n, d, c, b, a);
        } else {
            term(i, j + n, b, a, d, c);
            term(i + n, j, c, d, a, b);
        }
    }
    for (int i = 0; i < 2 * n; ++i) {
        double v = unary[i]; hard += std::abs(v);
        if (v > 0) flow.add(source, i, v);
        else if (v < 0) flow.add(i, sink, -v);
    }
    flow.add(source, fixed, hard);
    flow.add(fixed + n, sink, hard);
    auto cut = flow.cut(source, sink);
    auto labels = current;
    for (int i = 0; i < n; ++i)
        if (!cut[i] && cut[i + n]) labels[i] = proposal[i];
    return labels;
}

inline bool improve_by_shifts(const CircularMRF& model, std::vector<int>& labels, int fixed) {
    double best = model.energy(labels);
    bool improved = false;
    for (int pass = 0; pass < 4; ++pass) {
        bool changed = false;
        for (int step : {1, -1, 2, -2, 4, -4}) {
            auto proposal = labels;
            for (int i = 0; i < model.n; ++i) if (i != fixed) {
                proposal[i] = (labels[i] + step) % model.k;
                if (proposal[i] < 0) proposal[i] += model.k;
            }
            auto candidate = fuse(model, labels, proposal, fixed);
            double score = model.energy(candidate);
            if (score > best + 1e-10) {
                labels = std::move(candidate); best = score; changed = improved = true;
            }
        }
        if (!changed) break;
    }
    return improved;
}

// A common shift of a connected set changes only its boundary edges. Score
// all one-, two-, and three-node shifts using the singleton gains, correcting
// both endpoints of each internal edge. Allow the gauge node to move too.
inline void polish_local_shifts(const CircularMRF& model, std::vector<int>& labels,
                                int fixed, double budget_s) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::duration<double>(budget_s);
    const int fixed_label = labels[fixed], n = model.n, k = model.k;
    std::vector<std::unordered_map<int, double>> correction(n);
    for (auto [i, j] : model.edges) correction[i][j] = correction[j][i] = 0.;
    std::vector<std::vector<int>> neighbors(n);
    for (int i = 0; i < n; ++i) {
        for (const auto& item : correction[i]) neighbors[i].push_back(item.first);
        std::sort(neighbors[i].begin(), neighbors[i].end());
    }
    double energy = model.energy(labels);
    std::vector<double> unary(n);
    while (Clock::now() < deadline) {
        double best_gain = 1e-10;
        int best_step = 0;
        std::array<int, 3> best_nodes = {-1, -1, -1};
        for (int step : {1, -1, 2, -2, 4, -4}) {
            if (Clock::now() >= deadline) break;
            step %= k;
            if (step == 0) continue;
            std::fill(unary.begin(), unary.end(), 0.);
            for (auto& row : correction) for (auto& entry : row) entry.second = 0.;
            for (int e = 0; e < static_cast<int>(model.edges.size()); ++e) {
                auto [i, j] = model.edges[e];
                const int d = (labels[j] - labels[i] + k) % k;
                const auto& w = model.weights[e];
                const double left = w[(d-step+k)%k] - w[d];
                const double right = w[(d+step+k)%k] - w[d];
                unary[i] += left;
                unary[j] += right;
                correction[i][j] -= left+right;
                correction[j][i] -= left+right;
            }
            auto consider = [&](double gain, int i, int j = -1, int l = -1) {
                if (gain > best_gain) {
                    best_gain = gain;
                    best_step = step;
                    best_nodes = {i, j, l};
                }
            };
            for (int i = 0; i < n && Clock::now() < deadline; ++i) {
                consider(unary[i], i);
                const auto& adjacent = neighbors[i];
                for (size_t a = 0; a < adjacent.size(); ++a) {
                    const int j = adjacent[a];
                    const double pair_gain = unary[i]+unary[j]+correction[i].at(j);
                    if (i < j) consider(pair_gain, i, j);
                    for (size_t b = a+1; b < adjacent.size(); ++b) {
                        const int l = adjacent[b];
                        auto edge = correction[j].find(l);
                        if (edge != correction[j].end() && (j < i || l < i)) continue;
                        const double closing = edge == correction[j].end() ? 0. : edge->second;
                        consider(pair_gain+unary[l]+correction[i].at(l)+closing, i, j, l);
                    }
                }
            }
        }
        if (!best_step) break;
        auto candidate = labels;
        for (int i : best_nodes) if (i >= 0) candidate[i] = (labels[i]+best_step+k)%k;
        const double next = model.energy(candidate);
        if (next <= energy+1e-10) break;
        energy = next;
        labels.swap(candidate);
    }
    const int gauge = fixed_label-labels[fixed];
    for (auto& a : labels) a = (a+gauge+k)%k;
}
} // namespace optrot1d
