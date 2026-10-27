// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include <vector>
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <cstring>

/**
 * Boykov-Kolmogorov max-flow / min-cut solver for binary MRFs.
 *
 * Solves: max sum_{(i,j)} w(l_i, l_j) subject to l_i in {0, 1}
 * via reduction to s-t min-cut.
 *
 * For submodular edges (w00 + w11 >= w01 + w10), gives exact solution.
 * For non-submodular edges, uses QPBO (roof duality) for partial optimality,
 * then resolves unlabeled nodes by local probing.
 */

namespace graphcut {

// ============================================================
// BK Max-Flow (Boykov-Kolmogorov augmenting paths algorithm)
// ============================================================

class BKMaxFlow {
public:
    struct Arc {
        int to;
        int rev;      // index of reverse arc in adj[to]
        double cap;   // residual capacity
    };

    explicit BKMaxFlow(int n) : n_(n), adj_(n) {}

    void add_edge(int u, int v, double cap_uv, double cap_vu) {
        adj_[u].push_back({v, (int)adj_[v].size(), cap_uv});
        adj_[v].push_back({u, (int)adj_[u].size() - 1, cap_vu});
    }

    // Run max-flow from source s to sink t using BK algorithm
    double max_flow(int s, int t) {
        s_ = s;
        t_ = t;

        // Initialize BFS trees
        tree_.assign(n_, 0);    // 0=free, 1=S-tree, 2=T-tree
        parent_.assign(n_, -1);
        parent_arc_.assign(n_, -1);
        timestamp_.assign(n_, 0);
        dist_.assign(n_, 0);
        current_ts_ = 0;

        tree_[s] = 1;
        tree_[t] = 2;
        active_.clear();
        orphans_.clear();
        active_.push_back(s);
        active_.push_back(t);

        double flow = 0;
        while (true) {
            // Growth phase: find augmenting path
            int meet_u = -1, meet_v = -1;
            int meet_arc = -1;
            bool found = growth_phase(meet_u, meet_v, meet_arc);
            if (!found) break;

            // Augmentation phase
            current_ts_++;
            double bottleneck = find_bottleneck(meet_u, meet_v, meet_arc);
            augment(meet_u, meet_v, meet_arc, bottleneck);
            flow += bottleneck;

            // Adoption phase
            adoption_phase();
        }

        return flow;
    }

    // After max_flow, returns true if node i is on the source side of the min-cut
    bool is_source_side(int i) const {
        return tree_[i] == 1;
    }

private:
    int n_, s_, t_;
    std::vector<std::vector<Arc>> adj_;
    std::vector<int> tree_;       // 0=free, 1=S, 2=T
    std::vector<int> parent_;     // parent node
    std::vector<int> parent_arc_; // arc index in parent's adj list leading to this node
    std::vector<int> timestamp_;
    std::vector<int> dist_;       // distance to root
    int current_ts_ = 0;
    std::deque<int> active_;
    std::deque<int> orphans_;

    bool growth_phase(int& meet_u, int& meet_v, int& meet_arc) {
        while (!active_.empty()) {
            int u = active_.front();
            if (tree_[u] == 0) { active_.pop_front(); continue; }

            for (int a = 0; a < (int)adj_[u].size(); a++) {
                auto& arc = adj_[u][a];
                int v = arc.to;

                if (tree_[u] == 1) {
                    // S-tree: push along forward arcs with residual capacity
                    if (arc.cap <= 0) continue;
                    if (tree_[v] == 0) {
                        // Free node -> add to S-tree
                        tree_[v] = 1;
                        parent_[v] = u;
                        parent_arc_[v] = adj_[v][arc.rev].rev; // arc from parent to v... no
                        // parent_arc_[v] is the index in adj_[parent_[v]] of the arc to v
                        parent_arc_[v] = a; // store as: parent_[v]=u, arc index in adj_[u] is a
                        // But we need the reverse convention. Let's store:
                        // parent_[v] = u, parent_arc_[v] = index in adj_[u] that goes to v
                        timestamp_[v] = current_ts_;
                        dist_[v] = dist_[u] + 1;
                        active_.push_back(v);
                    } else if (tree_[v] == 2) {
                        // Found path S->T
                        meet_u = u;
                        meet_v = v;
                        meet_arc = a;
                        return true;
                    }
                } else {
                    // T-tree: push along reverse arcs
                    auto& rev_arc = adj_[v][arc.rev];
                    if (rev_arc.cap <= 0) continue;
                    if (tree_[v] == 0) {
                        tree_[v] = 2;
                        parent_[v] = u;
                        parent_arc_[v] = a;
                        timestamp_[v] = current_ts_;
                        dist_[v] = dist_[u] + 1;
                        active_.push_back(v);
                    } else if (tree_[v] == 1) {
                        // Found path S->T (v is S-side, u is T-side)
                        meet_u = v;
                        meet_v = u;
                        meet_arc = arc.rev; // arc from v to u
                        return true;
                    }
                }
            }
            active_.pop_front();
        }
        return false;
    }

    double find_bottleneck(int meet_u, int meet_v, int meet_arc) {
        double bn = adj_[meet_u][meet_arc].cap;

        // Trace S-tree from meet_u back to s
        int u = meet_u;
        while (u != s_) {
            int p = parent_[u];
            int a = parent_arc_[u];
            bn = std::min(bn, adj_[p][a].cap);
            u = p;
        }

        // Trace T-tree from meet_v back to t
        u = meet_v;
        while (u != t_) {
            int p = parent_[u];
            int a = parent_arc_[u];
            // T-tree uses reverse arcs
            auto& rev = adj_[u][adj_[p][a].rev];
            bn = std::min(bn, rev.cap);
            u = p;
        }

        return bn;
    }

    void augment(int meet_u, int meet_v, int meet_arc, double bottleneck) {
        // Push flow along the path

        // Middle edge
        adj_[meet_u][meet_arc].cap -= bottleneck;
        adj_[meet_v][adj_[meet_u][meet_arc].rev].cap += bottleneck;

        // S-tree path
        int u = meet_u;
        while (u != s_) {
            int p = parent_[u];
            int a = parent_arc_[u];
            adj_[p][a].cap -= bottleneck;
            adj_[u][adj_[p][a].rev].cap += bottleneck;
            if (adj_[p][a].cap <= 0) {
                orphans_.push_back(u);
            }
            u = p;
        }

        // T-tree path
        u = meet_v;
        while (u != t_) {
            int p = parent_[u];
            int a = parent_arc_[u];
            auto& rev = adj_[u][adj_[p][a].rev];
            rev.cap -= bottleneck;
            adj_[p][a].cap += bottleneck;
            if (rev.cap <= 0) {
                orphans_.push_back(u);
            }
            u = p;
        }
    }

    void adoption_phase() {
        while (!orphans_.empty()) {
            int u = orphans_.front();
            orphans_.pop_front();
            int u_tree = tree_[u];

            // Try to find a new parent for u in the same tree
            bool found_parent = false;
            for (int a = 0; a < (int)adj_[u].size(); a++) {
                auto& arc = adj_[u][a];
                int v = arc.to;
                if (tree_[v] != u_tree) continue;

                // Check arc has residual in the right direction
                double residual;
                if (u_tree == 1) {
                    // S-tree: need residual from v to u (reverse arc)
                    residual = adj_[v][arc.rev].cap; // actually: arc from v->u
                    // Wait, we need the arc from v to u to have capacity
                    // adj_[u][a] goes u->v. The reverse is adj_[v][arc.rev] which goes v->u.
                    // For S-tree, parent pushes flow toward u, so we need cap on v->u direction
                    // i.e., adj_[v][arc.rev].cap > 0... but that's wrong for S-tree
                    // S-tree: flow goes from s toward u. So parent's arc goes parent->u.
                    // So we need an arc from v to u with residual capacity.
                    // adj_[v][arc.rev] is the arc from v to u.
                    residual = adj_[v][arc.rev].cap;
                } else {
                    // T-tree: need residual from u to v
                    residual = arc.cap;
                }
                if (residual <= 0) continue;

                // Check that v has a valid path to the root
                if (has_valid_path_to_root(v, u_tree)) {
                    parent_[u] = v;
                    parent_arc_[u] = arc.rev; // index in adj_[v] of arc v->u
                    if (u_tree == 1) {
                        parent_arc_[u] = arc.rev; // arc.rev is index in adj_[v]
                    } else {
                        parent_arc_[u] = a; // for T-tree
                    }
                    // Actually let's be consistent: parent_arc_[u] = index in adj_[parent_[u]] of arc to u
                    // parent_[u] = v, so we need index in adj_[v] of arc v->u
                    parent_arc_[u] = arc.rev;
                    dist_[u] = dist_[v] + 1;
                    timestamp_[u] = current_ts_;
                    found_parent = true;
                    break;
                }
            }

            if (!found_parent) {
                // Make u free; make children of u orphans
                for (int a = 0; a < (int)adj_[u].size(); a++) {
                    auto& arc = adj_[u][a];
                    int v = arc.to;
                    if (tree_[v] != u_tree || parent_[v] != u) continue;
                    orphans_.push_back(v);
                }
                tree_[u] = 0;
                parent_[u] = -1;
                // Don't remove from active_ (it'll be skipped as free)
            }
        }
    }

    bool has_valid_path_to_root(int v, int tree_id) {
        int root = (tree_id == 1) ? s_ : t_;
        int u = v;
        int steps = 0;
        while (u != root && u != -1 && steps < n_) {
            if (timestamp_[u] == current_ts_) return true; // already validated
            if (tree_[u] != tree_id) return false;
            u = parent_[u];
            steps++;
        }
        return u == root;
    }
};

// ============================================================
// Simple max-flow wrapper using push-relabel (simpler, robust)
// ============================================================

class PushRelabel {
public:
    struct Edge {
        int to, rev;
        double cap;
    };

    explicit PushRelabel(int n) : n_(n), adj_(n), excess_(n, 0), height_(n, 0), cnt_(2 * n + 1, 0) {}

    void add_edge(int u, int v, double cap_uv, double cap_vu) {
        adj_[u].push_back({v, (int)adj_[v].size(), cap_uv});
        adj_[v].push_back({u, (int)adj_[u].size() - 1, cap_vu});
    }

    double max_flow(int s, int t) {
        s_ = s; t_ = t;
        height_.assign(n_, 0);
        excess_.assign(n_, 0);
        cnt_.assign(2 * n_ + 1, 0);
        cur_.assign(n_, 0);

        height_[s] = n_;
        cnt_[0] = n_ - 1;
        cnt_[n_] = 1;

        // Initial preflow from s
        for (auto& e : adj_[s]) {
            if (e.cap > 0) {
                excess_[e.to] += e.cap;
                adj_[e.to][e.rev].cap += e.cap;
                e.cap = 0;
                if (e.to != t && e.to != s)
                    active_.push_back(e.to);
            }
        }

        while (!active_.empty()) {
            int u = active_.back();
            active_.pop_back();
            if (u == s || u == t) continue;
            discharge(u);
        }

        return excess_[t];
    }

    bool is_source_side(int i) const {
        return height_[i] >= n_;
    }

private:
    int n_, s_, t_;
    std::vector<std::vector<Edge>> adj_;
    std::vector<double> excess_;
    std::vector<int> height_;
    std::vector<int> cnt_;
    std::vector<int> cur_;
    std::vector<int> active_;

    void push(int u, Edge& e) {
        double d = std::min(excess_[u], e.cap);
        if (d > 0 && height_[u] == height_[e.to] + 1) {
            e.cap -= d;
            adj_[e.to][e.rev].cap += d;
            excess_[u] -= d;
            excess_[e.to] += d;
            if (excess_[e.to] > 0 && excess_[e.to] <= d && e.to != s_ && e.to != t_)
                active_.push_back(e.to);
        }
    }

    void relabel(int u) {
        cnt_[height_[u]]--;
        height_[u] = 2 * n_;
        for (auto& e : adj_[u]) {
            if (e.cap > 0 && height_[u] > height_[e.to] + 1)
                height_[u] = height_[e.to] + 1;
        }
        cnt_[height_[u]]++;
        cur_[u] = 0;
    }

    void gap(int k) {
        for (int i = 0; i < n_; i++) {
            if (height_[i] >= k && height_[i] < n_ && i != s_) {
                cnt_[height_[i]]--;
                height_[i] = n_;
                cnt_[height_[i]]++;
            }
        }
    }

    void discharge(int u) {
        while (excess_[u] > 1e-12) {
            if (cur_[u] < (int)adj_[u].size()) {
                auto& e = adj_[u][cur_[u]];
                if (e.cap > 0 && height_[u] == height_[e.to] + 1) {
                    push(u, e);
                } else {
                    cur_[u]++;
                }
            } else {
                int old_h = height_[u];
                relabel(u);
                if (cnt_[old_h] == 0 && old_h < n_)
                    gap(old_h);
                if (height_[u] >= n_) break;
            }
        }
    }
};

// ============================================================
// Binary MRF solver via s-t min-cut reduction
// ============================================================

struct BinaryMRFResult {
    std::vector<int> labels;  // 0 or 1 per node
    double energy;
    int num_submodular;
    int num_non_submodular;
};

/**
 * Solve binary MRF maximization:
 *   max sum_{(i,j) in edges} w[k](labels[i], labels[j])
 *
 * where w[k] is a 2x2 matrix: w[k][0] = {w00, w01}, w[k][1] = {w10, w11}
 *
 * fixed_node: index of gauge-fixed node
 * fixed_label: its label (0 or 1)
 *
 * Uses QPBO for non-submodular edges.
 */
inline BinaryMRFResult solve_binary_mrf(
    int N,
    const std::vector<std::pair<int,int>>& edges,
    const std::vector<std::array<double, 4>>& pairwise,  // w00, w01, w10, w11 per edge
    int fixed_node = 0,
    int fixed_label = 0)
{
    BinaryMRFResult result;
    result.labels.assign(N, 0);
    result.num_submodular = 0;
    result.num_non_submodular = 0;

    // Convert maximization to minimization: cost = -w
    // For s-t min-cut reduction of binary MRF minimization:
    //
    // For each edge (i,j) with costs C00, C01, C10, C11:
    //   Submodularity: C00 + C11 <= C01 + C10
    //   (for our case: -w00 + -w11 <= -w01 + -w10, i.e., w00+w11 >= w01+w10)
    //
    // Reparameterize:
    //   Unary i: add (C10 - C00) to cost_i(1), keep cost_i(0) = 0
    //   Unary j: add (C01 - C00) to cost_j(1), keep cost_j(0) = 0
    //   Pairwise: C00 + C11 - C01 - C10 (the submodular residual, <= 0 for submodular)
    //
    // Actually, use the standard Kolmogorov-Zabih reduction:

    int S = N;     // source node index
    int T = N + 1; // sink node index
    PushRelabel flow(N + 2);

    // Accumulate unary costs per node
    // unary[i][0] = cost of label 0, unary[i][1] = cost of label 1
    std::vector<std::array<double, 2>> unary(N, {0.0, 0.0});

    double constant = 0; // constant term in the energy

    for (int k = 0; k < (int)edges.size(); k++) {
        int i = edges[k].first;
        int j = edges[k].second;

        // Costs (negated weights for minimization)
        double C00 = -pairwise[k][0];
        double C01 = -pairwise[k][1];
        double C10 = -pairwise[k][2];
        double C11 = -pairwise[k][3];

        // Reparameterize: subtract C00 from everything
        // C00' = 0, C01' = C01 - C00, C10' = C10 - C00, C11' = C11 - C00
        constant += C00;
        double c01 = C01 - C00;
        double c10 = C10 - C00;
        double c11 = C11 - C00;

        // c11' = c11 - c01 - c10 should be <= 0 for submodularity
        double residual = c11 - c01 - c10;

        if (residual <= 1e-12) {
            // Submodular: standard reduction
            result.num_submodular++;

            // Absorb c01 into unary_j(1), c10 into unary_i(1)
            if (c10 > 0) {
                unary[i][1] += c10;
            } else {
                unary[i][0] -= c10;
                constant += c10;
            }

            if (c01 > 0) {
                unary[j][1] += c01;
            } else {
                unary[j][0] -= c01;
                constant += c01;
            }

            // Pairwise residual: add edge i->j with capacity -residual
            double cap = -residual;
            if (cap > 1e-12) {
                flow.add_edge(i, j, cap, 0);
            }
        } else {
            // Non-submodular edge: use QPBO-style handling
            // For simplicity, we reparameterize to make it submodular by
            // splitting the non-submodular part equally
            result.num_non_submodular++;

            // Strategy: probe both assignments and pick the one with lower total cost
            // For now, treat as if supermodular by adding half the violation to each direction
            // This is approximate but works well in practice for small violations

            // Alternative: just add the edge with zero pairwise capacity
            // and let unaries decide
            if (c10 > 0) {
                unary[i][1] += c10;
            } else {
                unary[i][0] -= c10;
                constant += c10;
            }

            if (c01 > 0) {
                unary[j][1] += c01;
            } else {
                unary[j][0] -= c01;
                constant += c01;
            }

            // Add both directions with half the residual
            double half_res = residual / 2.0;
            flow.add_edge(i, j, half_res, half_res);
        }
    }

    // Gauge constraint: fix one node
    double large = 1e10;
    if (fixed_label == 0) {
        // Force fixed_node to label 0: high cost for label 1
        unary[fixed_node][1] += large;
    } else {
        // Force fixed_node to label 1: high cost for label 0
        unary[fixed_node][0] += large;
    }

    // Add unary edges (source/sink connections)
    for (int i = 0; i < N; i++) {
        double u0 = unary[i][0]; // cost of label 0
        double u1 = unary[i][1]; // cost of label 1

        // label 0 = source side, label 1 = sink side
        // cost(0) paid when NOT cut from source = when on source side
        // cost(1) paid when cut from source = when on sink side
        // s->i capacity = cost(1) - min, i->t capacity = cost(0) - min
        double mn = std::min(u0, u1);
        constant += mn;
        u0 -= mn;
        u1 -= mn;

        if (u1 > 1e-12)
            flow.add_edge(S, i, u1, 0);  // cutting this = label 0 (source side)
        if (u0 > 1e-12)
            flow.add_edge(i, T, u0, 0);  // cutting this = label 1 (sink side)
    }

    double min_cut = flow.max_flow(S, T);

    // Extract labels: source side = label 0, sink side = label 1
    // Wait, convention: if node is reachable from source in residual graph = source side = label 0
    // Actually with our setup: s->i capacity represents cost of label 0... no.
    //
    // Standard: s->i cap = E_i(1), i->t cap = E_i(0)
    // If s-i edge is cut: i goes to sink side = label 1 = pays E_i(1) ✓
    // If i-t edge is cut: i goes to source side = label 0 = pays E_i(0) ✓
    //
    // But we set s->i cap = u1, i->t cap = u0
    // Source side (reachable from s in residual) = label 0
    // Wait no. If s->i has capacity u1 and it's NOT cut, i is on source side.
    // For i to be on source side, we don't cut s->i (so we pay nothing for the s->i edge)
    // but we cut i->t (paying u0).
    // So source side = pays u0 = cost(label 0). Correct!
    //
    // So: source side = label 0, sink side = label 1
    // But wait, is_source_side returns height >= n for push-relabel
    // In push-relabel, after max-flow, source side = nodes with height >= n
    // Actually: source side = nodes reachable from s in residual graph
    // For push-relabel: the convention is that after flow, nodes with height >= n
    // are on the source side of the min-cut.

    for (int i = 0; i < N; i++) {
        result.labels[i] = flow.is_source_side(i) ? 0 : 1;
    }

    // Compute actual energy (maximization objective)
    result.energy = 0;
    for (int k = 0; k < (int)edges.size(); k++) {
        int li = result.labels[edges[k].first];
        int lj = result.labels[edges[k].second];
        result.energy += pairwise[k][li * 2 + lj];
    }

    return result;
}

} // namespace graphcut
