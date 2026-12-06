"""Experimental full-grid Fourier SDP bound (not the default search backend).

For pair-difference probabilities P[i,j,d], each Fourier matrix is PSD and has
trace N/sqrt(K) under the orthonormal FFT. Dropping integrality gives the finite
cyclic-group non-unique-games relaxation. See Bandeira et al.,
https://arxiv.org/abs/1505.03840 . All K frequencies are retained: there is no
unbounded Fourier truncation error.

ADMM supplies candidate duals. Bounds are evaluated independently using support
functions, not the ADMM objective or its convergence flag. For ANY real Lambda:

  max E <= support_simplex(C - Lambda)
           + N/sqrt(K) * sum_h lambda_max(FFT(Lambda)[h]).

The simplex set fixes P[i,i,:] to a delta at zero. This formula remains valid
before convergence. The relaxation can have an integrality gap. Memory is
O(N^2 K), with K/2+1 eigenvalue decompositions of N-by-N matrices per iteration.

"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
import time

import numpy as np


def coefficients(num_nodes, num_bins, edges, rel_angles, sigma_deg=5.0):
    """Use the native coarse kernel, including its strict truncation at the radius."""
    from .._core import coarse_coefficients
    return coarse_coefficients(num_nodes, num_bins, edges, rel_angles, sigma_deg)


def spectral_support(dual, *, map_fn=map, fixed_dc=False):
    """Return the Fourier support and its magnitude for the roundoff allowance."""
    n, _, k = dual.shape
    fourier = np.moveaxis(np.fft.fft(dual, axis=-1, norm="ortho"), -1, 0)
    # For a labeling the zero frequency is the all-ones matrix / sqrt(K).
    value = float(fourier[0].real.sum() / np.sqrt(k)) if fixed_dc else 0.
    magnitude = abs(value)
    def block_support(h):
        block = (fourier[h] + fourier[h].T.conj()) / 2
        eigenvalue = np.linalg.eigvalsh(block)[-1]
        return h, eigenvalue, np.linalg.norm(block)

    for h, eigenvalue, norm in map_fn(block_support, range(int(fixed_dc), k // 2 + 1)):
        multiplicity = 1 if h == 0 or (k % 2 == 0 and h == k // 2) else 2
        value += multiplicity * n / np.sqrt(k) * eigenvalue
        magnitude += multiplicity * n / np.sqrt(k) * norm
    return value, magnitude


def dual_upper_bound(c, dual, *, map_fn=map):
    """Evaluate a bound for an arbitrary dual; no PSD feasibility is assumed."""
    n = len(c)
    diagonal = np.arange(n)
    residual = c - dual
    maxima = residual.max(axis=-1)
    maxima[diagonal, diagonal] = residual[diagonal, diagonal, 0]
    spectral, magnitude = spectral_support(dual, map_fn=map_fn)
    value = float(maxima.sum()) + spectral
    magnitude += np.abs(c).sum() + np.abs(dual).sum()
    # Allow for FFT, eigenvalue, and accumulation roundoff. This is a numerical
    # certificate, using the same floating-point convention as the C++ solver.
    return value + 256 * np.finfo(float).eps * n * (1 + magnitude)


def _simplex_projection(values):
    sorted_values = np.sort(values, axis=-1)[..., ::-1]
    thresholds = (sorted_values.cumsum(axis=-1) - 1) / np.arange(1, values.shape[-1] + 1)
    count = (sorted_values > thresholds).sum(axis=-1)
    threshold = np.take_along_axis(thresholds, (count - 1)[..., None], axis=-1)
    return np.maximum(values - threshold, 0)


def _psd_projection(values, *, map_fn=map):
    k = values.shape[-1]
    fourier = np.moveaxis(np.fft.fft(values, axis=-1, norm="ortho"), -1, 0).copy()
    def project_block(h):
        matrix = (fourier[h] + fourier[h].T.conj()) / 2
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        return h, (eigenvectors * np.maximum(eigenvalues, 0)) @ eigenvectors.T.conj()

    for h, projected in map_fn(project_block, range(k // 2 + 1)):
        fourier[h] = projected
        if h and 2 * h != k:
            fourier[k - h] = fourier[h].conj()
    return np.fft.ifft(np.moveaxis(fourier, 0, -1), axis=-1, norm="ortho").real


@dataclass
class FourierBound:
    upper_bound: float
    primal: float
    dual: np.ndarray
    iterations: int
    elapsed_s: float
    probabilities: np.ndarray


def fourier_bound(c, labels, budget_s=60.0, max_iterations=3000, rho=0.2,
                  workers=1):
    """Bound a coarse objective without using ground-truth labels or inliers."""
    if c.ndim != 3 or c.shape[0] != c.shape[1] or c.shape[-1] < 2:
        raise ValueError("coefficients must have shape (N,N,K), K >= 2")
    if not np.isfinite(c).all() or not np.isfinite(rho) or rho <= 0:
        raise ValueError("coefficients and positive rho must be finite")
    if not np.isfinite(budget_s) or budget_s < 0 or max_iterations < 0:
        raise ValueError("budgets must be nonnegative and finite")
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    n, _, k = c.shape
    labels = np.asarray(labels)
    if labels.shape != (n,) or np.any(labels != labels.astype(int)) or np.any(labels < 0) or np.any(labels >= k):
        raise ValueError("invalid coarse labels")
    labels = labels.astype(int)
    start = time.perf_counter()
    diagonal = np.arange(n)
    probabilities = np.eye(k)[(labels[None, :] - labels[:, None]) % k]
    primal = float((c * probabilities).sum())
    cone = probabilities.copy()
    scaled_dual = np.zeros_like(c)
    best_dual = scaled_dual.copy()
    iteration = 0
    # Different Fourier blocks and rows of the simplex projection are
    # independent. Limit BLAS to one thread when using multiple workers.
    with (ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()) as pool:
        mapper = pool.map if pool is not None else map
        best = dual_upper_bound(c, best_dual, map_fn=mapper)
        for iteration in range(1, max_iterations + 1):
            if time.perf_counter() - start >= budget_s:
                iteration -= 1
                break
            values = cone - scaled_dual + c / rho
            if pool is not None and n >= 2 * workers:
                probabilities = np.concatenate(list(mapper(
                    _simplex_projection, np.array_split(values, workers, axis=0))), axis=0)
            else:
                probabilities = _simplex_projection(values)
            probabilities[diagonal, diagonal] = 0
            probabilities[diagonal, diagonal, 0] = 1
            relaxed = 1.6 * probabilities - 0.6 * cone
            updated = _psd_projection(relaxed + scaled_dual, map_fn=mapper)
            scaled_dual += relaxed - updated
            cone = updated
            if iteration % 10 == 0:
                candidate = dual_upper_bound(c, rho * scaled_dual, map_fn=mapper)
                if candidate < best:
                    best = candidate
                    best_dual = rho * scaled_dual.copy()
                if best - primal <= 1e-6:
                    break
        if iteration % 10:
            candidate = dual_upper_bound(c, rho * scaled_dual, map_fn=mapper)
            if candidate < best:
                best = candidate
                best_dual = rho * scaled_dual.copy()
    return FourierBound(best, primal, best_dual, iteration, time.perf_counter() - start,
                        probabilities)
