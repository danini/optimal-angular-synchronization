// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include "icm_solver_1d.h"
#include "primal_fusion.h"
#include "primal_tempering.h"
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bnb {

inline double relative_optimality_gap(double lower, double upper) {
    if (!std::isfinite(lower) || !std::isfinite(upper))
        return std::numeric_limits<double>::infinity();
    return upper > 0 ? std::max(0.0, upper - lower) / upper : 0.0;
}

inline bool gap_within_tolerance(double lower, double upper, double relative_tolerance) {
    return std::isfinite(lower) && std::isfinite(upper) &&
        (upper - lower <= 1e-6 || lower >= (1.0 - relative_tolerance) * upper);
}

struct BnBResult {
    std::unordered_map<int, int> assignment;
    double energy = 0;
    double upper_bound = std::numeric_limits<double>::infinity();
    double absolute_gap = std::numeric_limits<double>::infinity();
    bool certified_optimal = false;
    bool certified_within_tolerance = false;
    std::string termination = "not_started";
    long long nodes_explored = 0;
};

// Exact search over circular differences. Every original labeling is feasible
// for this relaxation, including labels far from the ICM incumbent. Triangle
// factors enforce d_ij + d_jk = d_ik (mod K). Their messages reparameterize, but
// never change, the objective. The sum of the factor maxima is an upper bound.
// Domains are removed only using this bound or exact cycle consistency.
class BnBSolver {
    using Clock = std::chrono::steady_clock;
    static constexpr double closed_ = -std::numeric_limits<double>::infinity();
    static constexpr double tolerance_ = 1e-6;
    struct Edge { int i, j; std::vector<double> weight; };
    struct Triangle { std::array<int, 3> edge; };
    struct State {
        std::vector<std::vector<int>> domain;
        std::vector<unsigned char> active;
        std::vector<double> unary, message, conditional_bound;
    };
    // Potentials are value(node) - value(parent), modulo K.
    struct UnionFind {
        int k;
        std::vector<int> parent, size, delta;
        explicit UnionFind(int n, int bins) : k(bins), parent(n), size(n, 1), delta(n, 0) {
            std::iota(parent.begin(), parent.end(), 0);
        }
        int mod(int a) const { a %= k; return a < 0 ? a + k : a; }
        int find(int a) {
            if (parent[a] == a) return a;
            int p = parent[a];
            parent[a] = find(p);
            delta[a] = mod(delta[a] + delta[p]);
            return parent[a];
        }
        bool join(int a, int b, int d) {
            int ra = find(a), rb = find(b);
            if (ra == rb) return mod(delta[b] - delta[a]) == d;
            int offset = mod(d + delta[a] - delta[b]);
            if (size[ra] < size[rb]) {
                parent[ra] = rb; delta[ra] = mod(-offset); size[rb] += size[ra];
            } else {
                parent[rb] = ra; delta[rb] = offset; size[ra] += size[rb];
            }
            return true;
        }
    };

public:
    BnBSolver(int n, int k, const std::vector<std::pair<int, int>>& pairs,
              const std::vector<double>& rel_angles, double search_rad,
              double sigma_rad, int fixed_camera = 0, int fixed_bin = 0,
              bool verbose = true, int num_threads = 0, double relative_gap_tolerance = .01,
              bool retained_only = false)
        : model_(n, k, pairs, rel_angles, search_rad, sigma_rad), n_(n), k_(k),
          fixed_cam_(fixed_camera), fixed_bin_(fixed_bin), verbose_(verbose),
          retained_only_(retained_only), relative_gap_tolerance_(relative_gap_tolerance) {
        if (fixed_cam_ < 0 || fixed_cam_ >= n_ || fixed_bin_ < 0 || fixed_bin_ >= k_)
            throw std::invalid_argument("invalid gauge");
        if (!std::isfinite(relative_gap_tolerance_) || relative_gap_tolerance_ < 0 ||
            relative_gap_tolerance_ >= 1)
            throw std::invalid_argument("relative_gap_tolerance must be in [0, 1)");
        threads_ = 1;
#ifdef _OPENMP
        threads_ = num_threads > 0 ? num_threads : omp_get_max_threads();
#endif
        build_graph();
    }

    BnBResult solve(int max_restarts_icm = 100, long long max_nodes = 5000000,
                    double max_time_sec = 10.0, double init_energy = -1e300,
                    const std::unordered_map<int, int>* init_assignment = nullptr) {
        (void)init_energy; // Recompute the incumbent; a supplied score is not a proof.
        if (!std::isfinite(max_time_sec) || max_time_sec < 0 || max_nodes < 0)
            throw std::invalid_argument("search budgets must be finite and nonnegative");
        start_ = Clock::now(); max_time_ = max_time_sec; max_nodes_ = max_nodes;
        nodes_ = 0; time_limit_ = false; node_limit_ = false; closed_bound_ = closed_;
        best_labels_.assign(n_, 0);
        if (init_assignment) {
            for (int i = 0; i < n_; ++i) {
                auto it = init_assignment->find(i);
                if (it == init_assignment->end() || it->second < 0 || it->second >= k_)
                    throw std::invalid_argument("invalid initial assignment");
                best_labels_[i] = it->second;
            }
        } else {
            // Standalone callers get the same full-domain primal search.
            std::mt19937 rng(42);
            double best = closed_;
            for (int restart = 0; restart < std::max(1, max_restarts_icm); ++restart) {
                std::vector<int> lab(n_);
                for (int& a : lab) a = rng() % k_;
                lab[fixed_cam_] = fixed_bin_;
                polish(lab);
                double score = model_.energy(lab);
                if (score > best) { best = score; best_labels_ = std::move(lab); }
            }
        }
        normalize(best_labels_);
        if (retained_only_) build_retained_domains(best_labels_);
        if (max_time_ > 0) improve_shifts(best_labels_);
        best_ = model_.energy(best_labels_);
        State root;
        root.domain.resize(edges_.size());
        root.active.assign(edges_.size() * k_, 0);
        root.unary.assign(edges_.size() * k_, 0.0);
        root.message.assign(triangles_.size() * 3 * k_, 0.0);
        long double root_sum = 0;
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            if (retained_only_) {
                const auto& di = retained_domains_[edges_[e].i];
                const auto& dj = retained_domains_[edges_[e].j];
                for (int a : di)
                    for (int b : dj)
                        root.active[e * k_ + mod(b - a)] = 1;
                double mx = closed_;
                for (int d = 0; d < k_; ++d) {
                    if (!root.active[e * k_ + d]) continue;
                    root.domain[e].push_back(d);
                    root.unary[e * k_ + d] = edges_[e].weight[d];
                    mx = std::max(mx, edges_[e].weight[d]);
                }
                root_sum += mx;
            } else {
                root.domain[e].resize(k_);
                std::iota(root.domain[e].begin(), root.domain[e].end(), 0);
                std::fill(root.active.begin() + e * k_, root.active.begin() + (e + 1) * k_, 1);
                std::copy(edges_[e].weight.begin(), edges_[e].weight.end(), root.unary.begin() + e * k_);
                root_sum += *std::max_element(edges_[e].weight.begin(), edges_[e].weight.end());
            }
        }
        double root_bound = static_cast<double>(root_sum) + rounding_guard(static_cast<double>(root_sum));
        double open = search(root, root_bound, 0);
        BnBResult result;
        result.energy = best_;
        // Include the bounds of tolerance-pruned subtrees, even if a later
        // incumbent improvement puts every remaining open node below them.
        result.upper_bound = std::max(best_, std::min(root_bound, std::max(open, closed_bound_)));
        result.absolute_gap = std::max(0.0, result.upper_bound - best_);
        result.certified_optimal = result.absolute_gap <= tolerance_;
        result.certified_within_tolerance = gap_within_tolerance(best_, result.upper_bound,
                                                               relative_gap_tolerance_);
        result.termination = result.certified_optimal ? "optimal" :
            (result.certified_within_tolerance ? "gap_tolerance" :
             (time_limit_ ? "time_limit" : (node_limit_ ? "node_limit" : "gap_remaining")));
        result.nodes_explored = nodes_;
        for (int i = 0; i < n_; ++i) result.assignment[i] = best_labels_[i];
        if (verbose_)
            std::cout << "  Cycle BnB: primal=" << best_ << " upper=" << result.upper_bound
                      << " gap=" << result.absolute_gap << " nodes=" << nodes_
                      << " triangles=" << triangles_.size() << " (" << result.termination << ")\n";
        return result;
    }

private:
    optrot1d::CircularMRF model_;
    int n_, k_, fixed_cam_, fixed_bin_, threads_;
    bool verbose_, retained_only_ = false, time_limit_ = false, node_limit_ = false;
    double relative_gap_tolerance_;
    std::vector<Edge> edges_;
    std::vector<Triangle> triangles_;
    std::vector<std::vector<int>> colors_;
    std::vector<unsigned char> retained_allowed_;
    std::vector<std::vector<int>> retained_domains_;
    std::vector<int> best_labels_;
    double best_ = closed_, closed_bound_ = closed_, max_time_ = 0;
    long long nodes_ = 0, max_nodes_ = 0;
    Clock::time_point start_;

    static int ctz64(std::uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
        return __builtin_ctzll(x);
#else
        int n = 0;
        while ((x & 1ULL) == 0) { x >>= 1; ++n; }
        return n;
#endif
    }
    int mod(int a) const { a %= k_; return a < 0 ? a + k_ : a; }
    double elapsed() const { return std::chrono::duration<double>(Clock::now() - start_).count(); }
    bool expired() {
        if (elapsed() >= max_time_) time_limit_ = true;
        return time_limit_;
    }
    static double rounding_guard(double magnitude) {
        return 128 * std::numeric_limits<double>::epsilon() * (1 + magnitude);
    }
    double close(double upper) {
        closed_bound_ = std::max(closed_bound_, upper);
        return closed_;
    }
    bool sufficient(double upper) const {
        return upper == closed_ || gap_within_tolerance(best_, upper, relative_gap_tolerance_);
    }
    void normalize(std::vector<int>& lab) const {
        int shift = fixed_bin_ - lab[fixed_cam_];
        for (int& a : lab) a = mod(a + shift);
    }
    void build_retained_domains(const std::vector<int>& center) {
        retained_allowed_.assign(n_ * k_, 0);
        retained_domains_.assign(n_, {});
        std::vector<double> scores(k_);
        for (int i = 0; i < n_; ++i) {
            if (i == fixed_cam_) {
                retained_allowed_[i * k_ + fixed_bin_] = 1;
                retained_domains_[i] = {fixed_bin_};
                continue;
            }
            model_.conditional_scores(i, center, scores);
            const double cutoff = 0.3 * (*std::max_element(scores.begin(), scores.end()));
            int count = 0;
            for (int a = 0; a < k_; ++a) {
                if (scores[a] >= cutoff || a == center[i]) {
                    retained_allowed_[i * k_ + a] = 1;
                    ++count;
                }
            }
            if (count < 3) {
                for (int delta = -2; delta <= 2; ++delta)
                    retained_allowed_[i * k_ + mod(center[i] + delta)] = 1;
            }
            for (int a = 0; a < k_; ++a)
                if (retained_allowed_[i * k_ + a]) retained_domains_[i].push_back(a);
        }
    }
    bool in_retained(const std::vector<int>& lab) const {
        if (!retained_only_) return true;
        for (int i = 0; i < n_; ++i)
            if (!retained_allowed_[i * k_ + lab[i]]) return false;
        return true;
    }
    bool improve_shifts(std::vector<int>& lab) const {
        if (!retained_only_) return optrot1d::improve_by_shifts(model_, lab, fixed_cam_);
        double best = model_.energy(lab);
        bool improved = false;
        for (int pass = 0; pass < 4; ++pass) {
            bool changed = false;
            for (int step : {1, -1, 2, -2, 4, -4}) {
                auto proposal = lab;
                bool any_move = false;
                for (int i = 0; i < n_; ++i) if (i != fixed_cam_) {
                    int cand = mod(lab[i] + step);
                    if (retained_allowed_[i * k_ + cand]) {
                        proposal[i] = cand;
                        if (cand != lab[i]) any_move = true;
                    }
                }
                if (!any_move) continue;
                auto candidate = optrot1d::fuse(model_, lab, proposal, fixed_cam_);
                double score = model_.energy(candidate);
                if (score > best + 1e-10) {
                    lab = std::move(candidate); best = score; changed = improved = true;
                }
            }
            if (!changed) break;
        }
        return improved;
    }
    void polish(std::vector<int>& lab) const {
        std::vector<double> scores(k_);
        for (int iter = 0; iter < 100; ++iter) {
            bool changed = false;
            for (int ii = 0; ii < n_; ++ii) {
                int i = iter % 2 ? n_ - ii - 1 : ii;
                if (i == fixed_cam_) continue;
                model_.conditional_scores(i, lab, scores);
                int a = lab[i];
                if (retained_only_) {
                    for (int cand : retained_domains_[i])
                        if (scores[cand] > scores[a] + 1e-12) a = cand;
                } else {
                    a = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
                }
                if (scores[a] > scores[lab[i]] + 1e-12) { lab[i] = a; changed = true; }
            }
            if (!changed) break;
        }
    }
    void consider(std::vector<int> lab, bool local_search = true) {
        normalize(lab);
        if (!in_retained(lab)) return;
        if (local_search) {
            polish(lab);
            if (improve_shifts(lab)) polish(lab);
        }
        double score = model_.energy(lab);
        if (score > best_) { best_ = score; best_labels_ = std::move(lab); }
    }
    void build_graph() {
        auto key = [](int i, int j) { return (std::uint64_t(i) << 32) | std::uint32_t(j); };
        std::unordered_map<std::uint64_t, int> index;
        std::vector<std::vector<int>> neighbors(n_);
        for (int e = 0; e < static_cast<int>(model_.edges.size()); ++e) {
            auto [i, j] = model_.edges[e];
            bool reverse = i > j;
            if (reverse) std::swap(i, j);
            auto inserted = index.emplace(key(i, j), static_cast<int>(edges_.size()));
            int dst = inserted.first->second;
            if (inserted.second) {
                edges_.push_back({i, j, std::vector<double>(k_, 0.0)});
                neighbors[i].push_back(j);
            }
            for (int d = 0; d < k_; ++d)
                edges_[dst].weight[d] += model_.weights[e][reverse ? mod(-d) : d];
        }
        for (int i = 0; i < n_; ++i) {
            auto& nb = neighbors[i];
            std::sort(nb.begin(), nb.end());
            for (int a = 0; a < static_cast<int>(nb.size()); ++a)
                for (int b = a + 1; b < static_cast<int>(nb.size()); ++b) {
                    int j = nb[a], h = nb[b];
                    auto it = index.find(key(j, h));
                    if (it != index.end()) triangles_.push_back({{
                        index.at(key(i, j)), it->second, index.at(key(i, h))}});
                }
        }
        // A color contains factors with disjoint edge variables. Their dual
        // updates commute, so parallel evaluation has no asynchronous races.
        std::vector<std::vector<int>> used(edges_.size());
        for (int t = 0; t < static_cast<int>(triangles_.size()); ++t) {
            std::vector<bool> taken(colors_.size(), false);
            for (int e : triangles_[t].edge) for (int c : used[e]) taken[c] = true;
            int c = 0;
            while (c < static_cast<int>(taken.size()) && taken[c]) ++c;
            if (c == static_cast<int>(colors_.size())) colors_.emplace_back();
            colors_[c].push_back(t);
            for (int e : triangles_[t].edge) used[e].push_back(c);
        }
    }

    // Max-marginals of a triangle in O(min(|D_a||D_b|, |D_a||D_c|,
    // |D_b||D_c|)), not K^3. Values obey x+y=z mod K exactly.
    double marginals(const State& s, const Triangle& t, const double* a,
                     const double* b, const double* c, double* ma, double* mb, double* mc) const {
        std::fill(ma, ma + k_, closed_); std::fill(mb, mb + k_, closed_); std::fill(mc, mc + k_, closed_);
        int ea = t.edge[0], eb = t.edge[1], ec = t.edge[2];
        const auto& da = s.domain[ea]; const auto& db = s.domain[eb]; const auto& dc = s.domain[ec];
        const auto* aa = s.active.data() + ea * k_;
        const auto* ab = s.active.data() + eb * k_;
        const auto* ac = s.active.data() + ec * k_;
        if (da.size() == static_cast<std::size_t>(k_) &&
            db.size() == static_cast<std::size_t>(k_) &&
            dc.size() == static_cast<std::size_t>(k_)) {
            // Before pruning, every combination is allowed. Splitting at the
            // circular wrap removes indexing branches and permits vectorized
            // updates of all three exact max-marginals.
            for (int x = 0; x < k_; ++x) {
                const double ax = a[x];
                double best_x = closed_;
                const int split = k_ - x;
#ifdef _OPENMP
#pragma omp simd reduction(max:best_x)
#endif
                for (int y = 0; y < split; ++y) {
                    const int z = x + y;
                    const double value = ax + b[y] + c[z];
                    best_x = std::max(best_x, value);
                    mb[y] = std::max(mb[y], value);
                    mc[z] = std::max(mc[z], value);
                }
#ifdef _OPENMP
#pragma omp simd reduction(max:best_x)
#endif
                for (int y = split; y < k_; ++y) {
                    const int z = x + y - k_;
                    const double value = ax + b[y] + c[z];
                    best_x = std::max(best_x, value);
                    mb[y] = std::max(mb[y], value);
                    mc[z] = std::max(mc[z], value);
                }
                ma[x] = best_x;
            }
            return *std::max_element(ma, ma + k_);
        }
        auto visit = [&](int x, int y, int z) {
            double v = a[x] + b[y] + c[z];
            ma[x] = std::max(ma[x], v); mb[y] = std::max(mb[y], v); mc[z] = std::max(mc[z], v);
        };
        if (dc.size() >= std::max(da.size(), db.size())) {
            for (int x : da) for (int y : db) { int z = x + y; if (z >= k_) z -= k_; if (ac[z]) visit(x, y, z); }
        } else if (db.size() >= da.size()) {
            for (int x : da) for (int z : dc) { int y = z - x; if (y < 0) y += k_; if (ab[y]) visit(x, y, z); }
        } else {
            for (int y : db) for (int z : dc) { int x = z - y; if (x < 0) x += k_; if (aa[x]) visit(x, y, z); }
        }
        return *std::max_element(ma, ma + k_);
    }
    bool update_triangle(State& s, int ti, std::vector<double>& scratch) const {
        const auto& t = triangles_[ti];
        double* a = scratch.data(); double* b = a + k_; double* c = b + k_;
        double* ma = c + k_; double* mb = ma + k_; double* mc = mb + k_;
        double* message = s.message.data() + std::size_t(ti) * 3 * k_;
        std::array<double*, 3> input{a, b, c}, marginal{ma, mb, mc};
        for (int p = 0; p < 3; ++p)
            for (int d : s.domain[t.edge[p]]) input[p][d] = s.unary[t.edge[p] * k_ + d] - message[p * k_ + d];
        if (marginals(s, t, a, b, c, ma, mb, mc) == closed_) return false;
        for (int p = 0; p < 3; ++p) {
            int e = t.edge[p];
            auto& domain = s.domain[e];
            domain.erase(std::remove_if(domain.begin(), domain.end(), [&](int d) {
                if (marginal[p][d] == closed_) { s.active[e * k_ + d] = 0; return true; }
                double u = marginal[p][d] / 3.0;
                s.unary[e * k_ + d] = u;
                message[p * k_ + d] = u - input[p][d];
                return false;
            }), domain.end());
        }
        return true;
    }
    bool sweep(State& s, bool reverse) {
        bool feasible = true;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_) reduction(&&:feasible)
#endif
        {
            std::vector<double> scratch(6 * k_);
            for (int cc = 0; cc < static_cast<int>(colors_.size()); ++cc) {
                const auto& color = colors_[reverse ? colors_.size() - cc - 1 : cc];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int j = 0; j < static_cast<int>(color.size()); ++j)
                    if (!update_triangle(s, color[j], scratch)) feasible = false;
            }
        }
        return feasible;
    }
    bool propagate(State& s, std::vector<int>* labeling = nullptr) const {
        UnionFind uf(n_, k_);
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            const auto& d = s.domain[e];
            if (d.empty()) return false;
            if (d.size() == 1 && !uf.join(edges_[e].i, edges_[e].j, d[0])) return false;
        }
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            const auto& edge = edges_[e];
            if (uf.find(edge.i) != uf.find(edge.j)) continue;
            int d = mod(uf.delta[edge.j] - uf.delta[edge.i]);
            if (!s.active[e * k_ + d]) return false;
            if (s.domain[e].size() > 1) restrict(s, e, d);
        }
        if (!retained_only_) {
            if (labeling) {
                labeling->resize(n_);
                for (int i = 0; i < n_; ++i) { uf.find(i); (*labeling)[i] = uf.delta[i]; }
            }
            return true;
        }
        // In retained_only mode, every connected component r of fixed differences
        // has a single free gauge shift s_r such that x_u = (s_r + delta[u]) mod K
        // must lie in retained_domains_[u] for every u in component r.
        const int words = (k_ + 63) / 64;
        const std::uint64_t last_mask = (k_ % 64) ? ((std::uint64_t(1) << (k_ % 64)) - 1) : ~std::uint64_t(0);
        std::vector<std::uint64_t> comp_mask(static_cast<std::size_t>(n_) * words);
        std::vector<std::uint64_t> u_mask(words);
        for (int pass = 0; ; ++pass) {
            for (int r = 0; r < n_; ++r) {
                if (uf.parent[r] != r) continue;
                for (int w = 0; w < words; ++w)
                    comp_mask[static_cast<std::size_t>(r) * words + w] =
                        (w + 1 == words) ? last_mask : ~std::uint64_t(0);
            }
            for (int u = 0; u < n_; ++u) {
                int r = uf.find(u);
                int du = uf.delta[u];
                std::fill(u_mask.begin(), u_mask.end(), 0);
                for (int a : retained_domains_[u]) {
                    int shift = mod(a - du);
                    u_mask[shift >> 6] |= std::uint64_t(1) << (shift & 63);
                }
                std::uint64_t any = 0;
                for (int w = 0; w < words; ++w) {
                    auto& cell = comp_mask[static_cast<std::size_t>(r) * words + w];
                    cell &= u_mask[w];
                    any |= cell;
                }
                if (any == 0) return false;
            }
            if (pass == 4) break;
            bool newly_fixed = false;
            for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
                auto& dom = s.domain[e];
                if (dom.size() <= 1) continue;
                const auto& edge = edges_[e];
                int ri = uf.find(edge.i), rj = uf.find(edge.j);
                if (ri == rj) {
                    int d = mod(uf.delta[edge.j] - uf.delta[edge.i]);
                    if (!s.active[e * k_ + d]) return false;
                    restrict(s, e, d);
                    continue;
                }
                int base = mod(uf.delta[edge.j] - uf.delta[edge.i]);
                if (words == 1) {
                    const std::uint64_t mi = comp_mask[ri], mj = comp_mask[rj];
                    dom.erase(std::remove_if(dom.begin(), dom.end(), [&](int d) {
                        int sh = mod(d - base);
                        std::uint64_t rot = sh == 0 ? mi : (((mi << sh) | (mi >> (k_ - sh))) & last_mask);
                        if ((rot & mj) == 0) { s.active[e * k_ + d] = 0; return true; }
                        return false;
                    }), dom.end());
                } else {
                    const std::uint64_t* mi = comp_mask.data() + static_cast<std::size_t>(ri) * words;
                    const std::uint64_t* mj = comp_mask.data() + static_cast<std::size_t>(rj) * words;
                    dom.erase(std::remove_if(dom.begin(), dom.end(), [&](int d) {
                        int sh = mod(d - base);
                        for (int w = 0; w < words; ++w) {
                            std::uint64_t bits = mi[w];
                            while (bits) {
                                int si = (w << 6) + ctz64(bits);
                                bits &= bits - 1;
                                int sj = si + sh;
                                if (sj >= k_) sj -= k_;
                                if ((mj[sj >> 6] >> (sj & 63)) & 1) return false;
                            }
                        }
                        s.active[e * k_ + d] = 0;
                        return true;
                    }), dom.end());
                }
                if (dom.empty()) return false;
                if (dom.size() == 1) {
                    if (!uf.join(edge.i, edge.j, dom[0])) return false;
                    newly_fixed = true;
                }
            }
            if (!newly_fixed) break;
        }
        if (labeling) {
            std::vector<int> shift(n_, 0);
            for (int r = 0; r < n_; ++r) {
                if (uf.parent[r] != r) continue;
                for (int w = 0; w < words; ++w) {
                    std::uint64_t bits = comp_mask[static_cast<std::size_t>(r) * words + w];
                    if (bits) { shift[r] = (w << 6) + ctz64(bits); break; }
                }
            }
            labeling->resize(n_);
            for (int i = 0; i < n_; ++i) {
                int r = uf.find(i);
                (*labeling)[i] = mod(shift[r] + uf.delta[i]);
            }
        }
        return true;
    }
    static void restrict(State& s, int edge, int d) {
        int k = static_cast<int>(s.active.size() / s.domain.size());
        for (int old : s.domain[edge]) s.active[edge * k + old] = 0;
        s.domain[edge] = {d}; s.active[edge * k + d] = 1;
    }

    // Independently reconstruct the unary terms from the original weights and
    // messages, avoiding accumulated update drift in the reported certificate.
    double bound(State& s, bool prune) {
        long double magnitude = 0;
        std::vector<long double> accumulated(s.unary.size());
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e)
            for (int d : s.domain[e]) accumulated[e * k_ + d] = edges_[e].weight[d];
        for (int t = 0; t < static_cast<int>(triangles_.size()); ++t)
            for (int p = 0; p < 3; ++p) {
                int e = triangles_[t].edge[p];
                for (int d : s.domain[e]) {
                    double msg = s.message[(std::size_t(t) * 3 + p) * k_ + d];
                    accumulated[e * k_ + d] += msg; magnitude += std::abs(msg);
                }
            }
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e)
            for (int d : s.domain[e]) s.unary[e * k_ + d] = static_cast<double>(accumulated[e * k_ + d]);
        std::vector<double> reduced(s.unary.size()), factor_max(triangles_.size());
        long double sum = 0;
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            if (s.domain[e].empty()) return closed_;
            double mx = closed_;
            for (int d : s.domain[e]) mx = std::max(mx, s.unary[e * k_ + d]);
            sum += mx; magnitude += std::abs(mx);
            for (int d : s.domain[e]) reduced[e * k_ + d] = s.unary[e * k_ + d] - mx;
        }
        bool feasible = true;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads_) reduction(&&:feasible)
#endif
        {
            std::vector<double> scratch(6 * k_);
            double* a = scratch.data(); double* b = a + k_; double* c = b + k_;
            double* ma = c + k_; double* mb = ma + k_; double* mc = mb + k_;
            std::array<double*, 3> input{a, b, c}, marginal{ma, mb, mc};
            for (const auto& color : colors_) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int j = 0; j < static_cast<int>(color.size()); ++j) {
                    int t = color[j];
                    for (int p = 0; p < 3; ++p)
                        for (int d : s.domain[triangles_[t].edge[p]])
                            input[p][d] = -s.message[(std::size_t(t) * 3 + p) * k_ + d];
                    double mx = marginals(s, triangles_[t], a, b, c, ma, mb, mc);
                    factor_max[t] = mx;
                    if (mx == closed_) { feasible = false; continue; }
                    if (prune) for (int p = 0; p < 3; ++p) {
                        int e = triangles_[t].edge[p];
                        for (int d : s.domain[e]) reduced[e * k_ + d] += marginal[p][d] - mx;
                    }
                }
            }
        }
        if (!feasible) return closed_;
        for (double v : factor_max) { sum += v; magnitude += std::abs(v); }
        double ub = static_cast<double>(sum) + rounding_guard(static_cast<double>(magnitude) + std::abs(best_));
        s.conditional_bound.assign(s.unary.size(), ub);
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e)
            for (int d : s.domain[e]) s.conditional_bound[e * k_ + d] = ub + reduced[e * k_ + d];
        if (prune) for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            auto& domain = s.domain[e];
            domain.erase(std::remove_if(domain.begin(), domain.end(), [&](int d) {
                if (ub + reduced[e * k_ + d] < best_ - tolerance_) {
                    s.active[e * k_ + d] = 0; return true;
                }
                return false;
            }), domain.end());
            if (domain.empty()) return closed_;
        }
        return ub;
    }
    void decode(const State& s) {
        struct Choice { int edge, delta; double margin; };
        std::vector<Choice> choices;
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            double first = closed_, second = closed_; int label = 0;
            for (int d : s.domain[e]) {
                double v = s.unary[e * k_ + d];
                if (v > first) { second = first; first = v; label = d; }
                else second = std::max(second, v);
            }
            choices.push_back({e, label, first - second});
        }
        std::stable_sort(choices.begin(), choices.end(), [](const Choice& a, const Choice& b) { return a.margin > b.margin; });
        UnionFind uf(n_, k_);
        for (auto choice : choices) {
            const auto& e = edges_[choice.edge];
            if (uf.find(e.i) != uf.find(e.j)) uf.join(e.i, e.j, choice.delta);
        }
        std::vector<int> lab(n_);
        for (int i = 0; i < n_; ++i) { uf.find(i); lab[i] = uf.delta[i]; }
        normalize(lab);
        if (retained_only_) {
            for (int i = 0; i < n_; ++i) {
                if (retained_allowed_[i * k_ + lab[i]]) continue;
                int best_a = retained_domains_[i].front();
                int best_dist = k_;
                for (int a : retained_domains_[i]) {
                    int dist = std::abs(a - lab[i]);
                    dist = std::min(dist, k_ - dist);
                    if (dist < best_dist) { best_dist = dist; best_a = a; }
                }
                lab[i] = best_a;
            }
        }
        consider(std::move(lab));
    }
    double search(State& state, double inherited, int depth) {
        if (sufficient(inherited)) return close(inherited);
        if (expired()) return inherited;
        if (nodes_ >= max_nodes_) { node_limit_ = true; return inherited; }
        ++nodes_;
        if (!propagate(state)) return closed_;
        double ub = inherited, previous = inherited;
        int stagnant = 0;
        // Root work is amortized over all descendants. Later nodes inherit its
        // messages and domains, instead of restarting the relaxation.
        int limit = depth == 0 ? 2000 : 100;
        for (int iter = 0; iter < limit; ++iter) {
            if (!sweep(state, iter % 2)) return closed_;
            if (iter % 5 == 4 || triangles_.empty() || expired()) {
                ub = std::min(ub, bound(state, true));
                if (sufficient(ub)) return close(ub);
                if (!propagate(state)) return closed_;
                if (iter % 20 == 4) decode(state);
                if (sufficient(ub)) return close(ub);
                if (expired()) return ub;
                // Spend a small part of a difficult root search on a stronger
                // incumbent. Easy instances retain the direct certificate path.
                if (depth == 0 && iter == 99 && n_ >= 20 &&
                    ub - best_ > .1 * std::max(1.0, best_)) {
                    double budget = std::min({5.0, .1 * max_time_, max_time_ - elapsed()});
                    if (retained_only_) {
                        if (fixed_cam_ == 0 && fixed_bin_ == 0) {
                            auto cand = optrot1d::polish_retained(model_, retained_domains_, best_labels_, budget);
                            if (model_.energy(cand) > best_) best_labels_ = std::move(cand);
                        }
                    } else {
                        optrot1d::improve_by_tempering(model_, best_labels_, fixed_cam_, budget, threads_);
                    }
                    best_ = model_.energy(best_labels_);
                    if (sufficient(ub)) return close(ub);
                    if (expired()) return ub;
                }
                stagnant = previous - ub < 1e-5 ? stagnant + 1 : 0;
                previous = ub;
                if (stagnant >= 3 || triangles_.empty()) break;
                if (depth == 0 && iter >= 499 && ub - best_ > .02 * std::max(1.0, best_)) break;
            }
        }
        // Branch only between distinct fixed components. Fixing one difference
        // joins two components, so recursion depth is at most N-1, even though
        // there are E difference variables.
        UnionFind uf(n_, k_);
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e)
            if (state.domain[e].size() == 1) uf.join(edges_[e].i, edges_[e].j, state.domain[e][0]);
        int branch = -1; double priority = -1;
        for (int e = 0; e < static_cast<int>(edges_.size()); ++e) {
            if (state.domain[e].size() <= 1 || uf.find(edges_[e].i) == uf.find(edges_[e].j)) continue;
            double p = (uf.size[uf.find(edges_[e].i)] + uf.size[uf.find(edges_[e].j)]) /
                       static_cast<double>(state.domain[e].size());
            if (p > priority) { priority = p; branch = e; }
        }
        if (branch < 0) {
            std::vector<int> lab;
            if (propagate(state, &lab)) consider(std::move(lab), false);
            return closed_;
        }
        struct Candidate { int label; double upper; };
        std::vector<Candidate> candidates;
        for (int d : state.domain[branch]) {
            double upper = std::min(ub, state.conditional_bound[branch * k_ + d]);
            if (sufficient(upper)) close(upper);
            else candidates.push_back({d, upper});
        }
        int incumbent = mod(best_labels_[edges_[branch].j] - best_labels_[edges_[branch].i]);
        std::stable_sort(candidates.begin(), candidates.end(), [&](const Candidate& a, const Candidate& b) {
            if (a.label == incumbent || b.label == incumbent)
                return a.label == incumbent && b.label != incumbent;
            return a.upper > b.upper;
        });
        double open = closed_;
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            const auto candidate = candidates[index];
            if (sufficient(ub)) { close(ub); break; }
            if (sufficient(candidate.upper)) { close(candidate.upper); continue; }
            if (expired() || nodes_ >= max_nodes_) {
                if (nodes_ >= max_nodes_) node_limit_ = true;
                for (std::size_t remaining = index; remaining < candidates.size(); ++remaining)
                    open = std::max(open, candidates[remaining].upper);
                break;
            }
            State child = state;
            restrict(child, branch, candidate.label);
            open = std::max(open, search(child, candidate.upper, depth + 1));
        }
        return open;
    }
};

} // namespace bnb
