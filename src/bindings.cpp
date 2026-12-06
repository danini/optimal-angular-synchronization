// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
//
// pybind11 bindings for the 1D rotation-averaging engine.
// The user-facing Python API lives in python/pyoptrot1d/__init__.py.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include "optrot1d/rotation_averaging_1d.h"

namespace py = pybind11;

void bind_reference_triangles(py::module_& m);
void bind_fusion_escapes(py::module_& m);

namespace {

py::tuple to_python(const RotAvg1DResult& result) {
    py::dict angles;
    for (const auto& [node, angle] : result.angles)
        angles[py::int_(node)] = angle;

    py::list mask;
    for (bool b : result.inlier_mask) mask.append(b);

    py::list errors;
    for (double e : result.edge_errors) errors.append(e);

    py::dict info;
    info["icm_ms"] = result.time_icm_ms;
    info["bnb_ms"] = result.time_bnb_ms;
    info["graphcut_ms"] = result.time_graphcut_ms;
    info["classify_ms"] = result.time_classify_ms;
    info["irls_ms"] = result.time_irls_ms;
    info["total_ms"] = result.time_icm_ms + result.time_bnb_ms +
                       result.time_graphcut_ms + result.time_classify_ms +
                       result.time_irls_ms;
    info["energy"] = result.energy;
    info["num_levels"] = result.num_levels_solved;
    info["bnb_nodes"] = result.bnb_nodes;
    info["upper_bound"] = result.upper_bound;
    info["absolute_gap"] = result.absolute_gap;
    info["certified_optimal"] = result.certified_optimal;
    info["certified_within_tolerance"] = result.certified_within_tolerance;
    info["relative_gap"] = result.relative_gap;
    info["relative_gap_tolerance"] = result.relative_gap_tolerance;
    info["termination"] = result.termination;
    info["coarse_labels"] = result.coarse_labels;

    return py::make_tuple(angles, mask, errors, info);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "Certifiably optimal robust angular synchronization (C++ core)";
    bind_reference_triangles(m);
    bind_fusion_escapes(m);

    m.def("coarse_coefficients", [](int n, int k,
              const std::vector<std::pair<int, int>>& edges,
              const std::vector<double>& angles, double sigma_deg) {
        if (n < 2 || k < 2) throw std::invalid_argument("invalid coarse grid");
        const double sigma = sigma_deg * M_PI / 180.0;
        const double radius = std::max(2.0 * M_PI / k, 3.0 * sigma);
        const optrot1d::CircularMRF model(n, k, edges, angles, radius, sigma);
        py::array_t<double> output({n, n, k});
        std::fill_n(output.mutable_data(), output.size(), 0.0);
        auto c = output.mutable_unchecked<3>();
        auto add = [](double& value, double half_weight) {
            // A repeated measurement must not round a coefficient downward.
            if (half_weight > 0.0) value = value == 0.0 ? half_weight :
                std::nextafter(value + half_weight, std::numeric_limits<double>::infinity());
        };
        for (size_t e = 0; e < edges.size(); ++e) {
            const auto [i, j] = edges[e];
            for (int d = 0; d < k; ++d) {
                double w = model.weights[e][d] * 0.5;
                add(c(i, j, d), w);
                add(c(j, i, (k - d) % k), w);
            }
        }
        return output;
    }, py::arg("num_nodes"), py::arg("num_bins"), py::arg("edges"),
       py::arg("rel_angles"), py::arg("sigma_deg") = 5.0,
       "Coarse circulant objective used by the C++ solver, with outward rounding on sums.");

    m.def("polish_coarse_witness", [](int n, int k, const std::vector<std::pair<int,int>>& edges,
              const std::vector<double>& angles, std::vector<int> labels, double sigma_deg, double seconds) {
        if (n < 2 || k < 2 || labels.size() != static_cast<size_t>(n) || labels.front() != 0 ||
            std::any_of(labels.begin(), labels.end(), [k](int a) { return a < 0 || a >= k; }) ||
            !std::isfinite(seconds) || seconds < 0)
            throw std::invalid_argument("invalid witness or polishing budget");
        const double sigma = sigma_deg * M_PI / 180.0;
        const optrot1d::CircularMRF model(n, k, edges, angles, std::max(2*M_PI/k, 3*sigma), sigma);
        optrot1d::polish_local_shifts(model, labels, 0, seconds);
        return labels;
    }, py::arg("num_nodes"), py::arg("num_bins"), py::arg("edges"), py::arg("rel_angles"),
       py::arg("labels"), py::arg("sigma_deg"), py::arg("seconds"),
       py::call_guard<py::gil_scoped_release>(),
       "Improve a feasible coarse witness using local shifts, keeping node zero fixed.");

    m.def("polish_retained_witness", [](int n, int k, const std::vector<std::pair<int, int>>& edges,
              const std::vector<double>& angles, const std::vector<std::vector<int>>& domains,
              std::vector<int> labels, double sigma_deg, double seconds) {
        if (n < 2 || k < 2) throw std::invalid_argument("invalid coarse grid");
        const double sigma = sigma_deg * M_PI / 180.;
        const optrot1d::CircularMRF model(n, k, edges, angles, std::max(2*M_PI/k, 3*sigma), sigma);
        return optrot1d::polish_retained(model, domains, std::move(labels), seconds);
    }, py::arg("num_nodes"), py::arg("num_bins"), py::arg("edges"), py::arg("rel_angles"),
       py::arg("domains"), py::arg("labels"), py::arg("sigma_deg"), py::arg("seconds"),
       py::call_guard<py::gil_scoped_release>());

    m.def("refine_coarse_labels", [](const std::vector<int>& labels, int bits, int levels,
              const std::vector<std::pair<int, int>>& edges, const std::vector<double>& angles,
              double threshold_deg, double sigma_deg, double classification_deg,
              bool bridge, bool irls, bool verbose, int threads) {
        RotAvg1DResult result;
        {
            py::gil_scoped_release release;
            if (bits < 1 || bits >= 30 || labels.size() < 2 || labels[0] != 0 ||
                !std::isfinite(threshold_deg) || threshold_deg <= 0. || !std::isfinite(classification_deg))
                throw std::invalid_argument("invalid coarse witness or refinement settings");
            const int k = 1 << bits;
            if (std::any_of(labels.begin(), labels.end(), [k](int a) { return a < 0 || a >= k; }))
                throw std::invalid_argument("coarse label outside grid");
            const double sigma = sigma_deg * M_PI / 180.;
            const optrot1d::CircularMRF model(labels.size(), k, edges, angles, std::max(2*M_PI/k, 3*sigma), sigma);
            result.coarse_labels = labels;
            result.energy = model.energy(labels);
            const double classify = classification_deg < 0. ? 3*threshold_deg : classification_deg;
            refine_coarse_labels(result, edges, angles, bits, levels, threshold_deg*M_PI/180., classify*M_PI/180.,
                                 bridge, irls, true, verbose, threads);
        }
        return to_python(result);
    }, "Refine a gauge-fixed coarse witness using the native graph cuts, classification and IRLS.");

    m.def("solve_1d_rotation_averaging",
        [](int num_nodes,
           const std::vector<std::pair<int, int>>& edges,
           const std::vector<double>& rel_angles,
           double inlier_threshold_deg,
           int num_levels,
           double sigma_deg,
           double classification_threshold_deg,
           bool bridge_components,
           bool use_irls,
           bool use_l1,
           bool verbose,
           bool skip_bnb,
           int initial_bits_override,
           double bnb_time_budget_s,
           long long bnb_max_nodes,
           int num_threads,
           double relative_gap_tolerance,
           bool polish_coarse) {
            RotAvg1DResult result;
            {
                py::gil_scoped_release release;
                result = solve_1d_rotation_averaging(
                    num_nodes, edges, rel_angles, inlier_threshold_deg,
                    num_levels, sigma_deg, classification_threshold_deg,
                    bridge_components, use_irls, use_l1, verbose, skip_bnb,
                    initial_bits_override, bnb_time_budget_s, bnb_max_nodes,
                    num_threads, relative_gap_tolerance, polish_coarse);
            }
            return to_python(result);
        },
        py::arg("num_nodes"),
        py::arg("edges"),
        py::arg("rel_angles"),
        py::arg("inlier_threshold_deg") = 5.0,
        py::arg("num_levels") = 12,
        py::arg("sigma_deg") = -1.0,
        py::arg("classification_threshold_deg") = -1.0,
        py::arg("bridge_components") = true,
        py::arg("use_irls") = true,
        py::arg("use_l1") = true,
        py::arg("verbose") = false,
        py::arg("skip_bnb") = false,
        py::arg("initial_bits_override") = -1,
        py::arg("bnb_time_budget_s") = 10.0,
        py::arg("bnb_max_nodes") = 5000000LL,
        py::arg("num_threads") = 0,
        py::arg("relative_gap_tolerance") = .01,
        py::arg("polish_coarse") = false,
        "Low-level solver. Returns (angles_dict, inlier_mask, edge_errors, info).");

    m.def("solve_1d_irls_only",
        [](int num_nodes,
           const std::vector<std::pair<int, int>>& edges,
           const std::vector<double>& rel_angles,
           double sigma_deg,
           bool use_l1,
           bool verbose) {
            RotAvg1DResult result;
            {
                py::gil_scoped_release release;
                result = solve_1d_irls_only(num_nodes, edges, rel_angles,
                                            sigma_deg, use_l1, verbose);
            }
            return to_python(result);
        },
        py::arg("num_nodes"),
        py::arg("edges"),
        py::arg("rel_angles"),
        py::arg("sigma_deg") = 5.0,
        py::arg("use_l1") = true,
        py::arg("verbose") = false,
        "L1-ADMM + Geman-McClure IRLS on all edges (no outlier filtering).");
}
