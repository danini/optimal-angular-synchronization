// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
#pragma once

#include "circular_mrf.h"
#include "primal_fusion.h"
#include <chrono>
#include <numeric>
#include <random>

namespace optrot1d {

// A Gibbs sweep over the actual retained labels, followed by zero-temperature
// coordinate ascent. The incumbent is feasible throughout the restricted search.
inline std::vector<int> polish_retained(const CircularMRF& model,
                                        const std::vector<std::vector<int>>& domains,
                                        std::vector<int> best, double seconds) {
    using Clock = std::chrono::steady_clock;
    if (!std::isfinite(seconds) || seconds < 0 || int(domains.size()) != model.n ||
        int(best.size()) != model.n || best.front() != 0 || domains.front() != std::vector<int>{0})
        throw std::invalid_argument("invalid retained domains or witness");
    std::vector<std::vector<bool>> allowed(model.n, std::vector<bool>(model.k));
    for (int i = 0; i < model.n; ++i) {
        for (int a : domains[i]) {
            if (a < 0 || a >= model.k || allowed[i][a])
                throw std::invalid_argument("invalid retained label");
            allowed[i][a] = true;
        }
        if (best[i] < 0 || best[i] >= model.k || !allowed[i][best[i]])
            throw std::invalid_argument("witness outside retained domains");
    }
    auto deadline = Clock::now() + std::chrono::duration<double>(seconds);
    std::vector<int> order(model.n - 1);
    std::iota(order.begin(), order.end(), 1);
    std::mt19937 rng(691);
    std::uniform_real_distribution<double> uniform;
    std::vector<double> rewards, cumulative(model.k);
    double best_score = model.energy(best);
    for (int cycle = 0; Clock::now() < deadline; ++cycle) {
        auto x = best;
        if (cycle % 3 == 1) {
            const int shift = cycle % 9 - 4;
            for (int i = 1; i < model.n; ++i) {
                int a = (x[i] + shift % model.k + model.k) % model.k;
                if (allowed[i][a]) x[i] = a;
            }
        }
        for (int sweep = 0; sweep < 48 && Clock::now() < deadline; ++sweep) {
            std::shuffle(order.begin(), order.end(), rng);
            const double temp = sweep < 40 ? .32 * (1 + cycle % 7) * std::exp(-.08 * sweep) : 0.;
            for (int i : order) {
                model.conditional_scores(i, x, rewards);
                const auto& choices = domains[i];
                int peak = *std::max_element(choices.begin(), choices.end(),
                    [&](int a, int b) { return rewards[a] < rewards[b]; });
                if (temp == 0.) {
                    x[i] = peak;
                    continue;
                }
                double total = 0.;
                for (size_t j = 0; j < choices.size(); ++j) {
                    double delta = rewards[choices[j]] - rewards[peak];
                    if (delta >= -18 * temp) total += std::exp(delta / temp);
                    cumulative[j] = total;
                }
                auto selected = std::lower_bound(cumulative.begin(), cumulative.begin() + choices.size(),
                                                 uniform(rng) * total);
                x[i] = choices[selected - cumulative.begin()];
            }
            double value = model.energy(x);
            if (value > best_score + 1e-10) {
                best_score = value;
                best = x;
            }
        }
    }
    return best;
}

// Replica exchange explores distinct coarse solutions when ICM stalls. This
// routine supplies feasible incumbents only: neither temperatures, sampled
// energies, nor convergence are used as upper bounds or stopping certificates.
inline void improve_by_tempering(const CircularMRF& model, std::vector<int>& labels,
                                 int fixed, double budget_s, int threads = 1) {
    using Clock = std::chrono::steady_clock;
    if (budget_s <= 0 || model.n < 2 || model.k < 2) return;
    const auto start = Clock::now();
    auto expired = [&] {
        return std::chrono::duration<double>(Clock::now() - start).count() >= budget_s;
    };
    constexpr int replicas = 32;
    const int n = model.n, k = model.k;
    const int fixed_label = labels[fixed];
    const double initial = model.energy(labels);
    std::vector<std::vector<int>> states(replicas, labels), incumbents(replicas, labels);
    std::vector<std::mt19937> generators;
    std::vector<double> temperatures(replicas), energies(replicas), best(replicas, initial);
    for (int r = 0; r < replicas; ++r) {
        generators.emplace_back(42 + 7919 * r);
        temperatures[r] = .03 * std::pow(2.0 / .03, double(r) / (replicas - 1));
        if (r) for (int i = 0; i < n; ++i)
            if (i != fixed) states[r][i] = generators[r]() % k;
        states[r][fixed] = fixed_label;
        energies[r] = model.energy(states[r]);
    }
    auto polish = [&](std::vector<int>& state) {
        std::vector<double> scores(k);
        for (int iteration = 0; iteration < 100; ++iteration) {
            bool changed = false;
            for (int i = 0; i < n; ++i) if (i != fixed) {
                model.conditional_scores(i, state, scores);
                int a = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
                if (scores[a] > scores[state[i]] + 1e-10) {
                    state[i] = a; changed = true;
                }
            }
            if (!changed) break;
        }
    };
    for (int iteration = 0; !expired(); ++iteration) {
        // Each replica owns its labels and RNG. Exchange takes place only
        // after the parallel region, so there are no concurrent state writes.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
        for (int r = 0; r < replicas; ++r) {
            auto& state = states[r];
            auto& rng = generators[r];
            std::uniform_real_distribution<double> uniform(0.0, 1.0);
            std::vector<double> scores(k), probabilities(k);
            std::vector<int> order;
            for (int i = 0; i < n; ++i) if (i != fixed) order.push_back(i);
            for (int sweep = 0; sweep < 10; ++sweep) {
                std::shuffle(order.begin(), order.end(), rng);
                for (int i : order) {
                    model.conditional_scores(i, state, scores);
                    double maximum = *std::max_element(scores.begin(), scores.end());
                    double sum = 0, old = scores[state[i]];
                    for (int d = 0; d < k; ++d) {
                        probabilities[d] = std::exp((scores[d] - maximum) / temperatures[r]);
                        sum += probabilities[d];
                    }
                    double sample = uniform(rng) * sum;
                    int d = 0;
                    for (; d < k - 1; ++d) {
                        sample -= probabilities[d];
                        if (sample <= 0) break;
                    }
                    energies[r] += scores[d] - old;
                    state[i] = d;
                }
            }
            if (iteration % 5 == 0) {
                auto candidate = state;
                polish(candidate);
                improve_by_shifts(model, candidate, fixed);
                polish(candidate);
                double energy = model.energy(candidate);
                if (energy > best[r]) {
                    best[r] = energy; incumbents[r] = std::move(candidate);
                }
                // Avoid accumulation drift in replica exchange decisions.
                energies[r] = model.energy(state);
            }
        }
        for (int r = iteration % 2; r + 1 < replicas; r += 2) {
            double log_ratio = (1 / temperatures[r] - 1 / temperatures[r + 1]) *
                               (energies[r + 1] - energies[r]);
            if (log_ratio >= 0 || std::generate_canonical<double, 32>(generators[0]) < std::exp(log_ratio)) {
                std::swap(states[r], states[r + 1]);
                std::swap(energies[r], energies[r + 1]);
            }
        }
    }
    int winner = static_cast<int>(std::max_element(best.begin(), best.end()) - best.begin());
    // The original objective is the final authority, including under roundoff.
    if (model.energy(incumbents[winner]) > initial) labels = std::move(incumbents[winner]);
}

} // namespace optrot1d
