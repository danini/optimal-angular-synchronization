// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Daniel Barath

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {

using DenseArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Each labeling of a triangle is represented by (a, b, b-a mod k).
// Read the original score table for every pass, including the final check.
double line_maxima(const double* table, const double* prices, py::ssize_t k,
                   double* maxima) {
    const double negative_infinity = -std::numeric_limits<double>::infinity();
    double largest = negative_infinity;
    if (maxima) std::fill_n(maxima, 3*k, negative_infinity);
    for (py::ssize_t a = 0; a < k; ++a) {
        py::ssize_t closing = a == 0 ? 0 : k-a;
        double row_max = negative_infinity;
        for (py::ssize_t b = 0; b < k; ++b) {
            const double score = table[a*k+b] - prices[a] - prices[k+b] - prices[2*k+closing];
            row_max = std::max(row_max, score);
            if (maxima) {
                maxima[k+b] = std::max(maxima[k+b], score);
                maxima[2*k+closing] = std::max(maxima[2*k+closing], score);
            }
            if (++closing == k) closing = 0;
        }
        if (maxima) maxima[a] = row_max;
        largest = std::max(largest, row_max);
    }
    return largest;
}

py::tuple balance_triangles(const DenseArray& tables, const DenseArray& proposals,
                            int passes, int workers) {
    if (tables.ndim() != 3 || proposals.ndim() != 3 || tables.shape(1) < 2 ||
        tables.shape(1) != tables.shape(2) || tables.shape(0) != proposals.shape(0) ||
        proposals.shape(1) != 3 || proposals.shape(2) != tables.shape(1) ||
        passes < 0 || workers < 1)
        throw std::invalid_argument("invalid triangle tables, prices, passes or worker count");
    const py::ssize_t count = tables.shape(0), k = tables.shape(1);
    DenseArray balanced({count, py::ssize_t{3}, k});
    DenseArray upper(count);
    auto* final_prices = balanced.mutable_data();
    auto* bounds = upper.mutable_data();
    const auto* scores = tables.data();
    std::copy_n(proposals.data(), proposals.size(), final_prices);
    {
        py::gil_scoped_release release;
#ifdef _OPENMP
        const int threads = static_cast<int>(std::min<py::ssize_t>(workers, std::max<py::ssize_t>(1, count)));
#pragma omp parallel num_threads(threads)
#endif
        {
            std::vector<double> maxima(3*k);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (py::ssize_t t = 0; t < count; ++t) {
                const double* table = scores + t*k*k;
                double* prices = final_prices + t*3*k;
                for (int pass = 0; pass < passes; ++pass) {
                    const double top = line_maxima(table, prices, k, maxima.data());
                    for (py::ssize_t j = 0; j < 3*k; ++j)
                        prices[j] += (maxima[j]-top)/3.0;
                }
                bounds[t] = line_maxima(table, prices, k, nullptr);
            }
        }
    }
    return py::make_tuple(std::move(balanced), std::move(upper));
}

} // namespace

void bind_reference_triangles(py::module_& m) {
    m.def("_balance_reference_triangles", &balance_triangles, py::arg("tables"), py::arg("prices"),
          py::arg("passes"), py::arg("workers"),
          "Balance three sets of triangle prices and check all relative rotations in double precision.");
}
