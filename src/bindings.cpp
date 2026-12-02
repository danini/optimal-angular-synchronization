// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath
//
// pybind11 bindings for the certified 1D rotation-averaging engine.
// The user-facing Python API lives in python/pyoptrot1d/__init__.py.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "optrot1d/rotation_averaging_1d.h"

namespace py = pybind11;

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
    info["certified"] = result.certified;
    info["gap"] = result.gap;
    info["bnb_nodes"] = result.bnb_nodes;

    return py::make_tuple(angles, mask, errors, info);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "Certifiably optimal robust angular synchronization (C++ core)";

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
           int num_threads) {
            RotAvg1DResult result;
            {
                py::gil_scoped_release release;
                result = solve_1d_rotation_averaging(
                    num_nodes, edges, rel_angles, inlier_threshold_deg,
                    num_levels, sigma_deg, classification_threshold_deg,
                    bridge_components, use_irls, use_l1, verbose, skip_bnb,
                    initial_bits_override, bnb_time_budget_s, bnb_max_nodes,
                    num_threads);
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
