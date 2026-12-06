"""Optional GPU implementation of the experimental full-frequency SDP.

Approximate PSD projections speed up ADMM. They are never used as evidence of
optimality: every returned bound is recomputed on the CPU in double precision
from the original coefficients and an arbitrary dual, including its eigenvalue
correction. PyTorch is imported only when this backend is requested.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import math
import time

import numpy as np

from .fourier import FourierBound, dual_upper_bound, fourier_bound


def _symmetric_spectral_part(matrices, steps, torch, *, positive):
    """Approximate the positive or negative part of a batch of real symmetric matrices."""
    size = matrices.shape[-1]
    if matrices.is_cuda and matrices.dtype == torch.float32 and size >= 64 and size % 8:
        # The reference blocks have 1 + features * degree rows. Zero padding
        # preserves their spectral parts and aligns batched GPU products.
        padding = -size % 16
        matrices = torch.nn.functional.pad(matrices, (0, padding, 0, padding))
    scale = torch.minimum(torch.linalg.matrix_norm(matrices), matrices.abs().sum(-1).amax(-1))
    sign = matrices / scale.clamp_min(1e-20)[:, None, None]
    for iteration in range(steps):
        # Fuse the weighted addition into the product. The polynomial of a
        # symmetric matrix is symmetric. Periodically correct roundoff drift.
        sign = torch.baddbmm(sign, sign @ sign, sign, beta=1.5, alpha=-.5)
        if (iteration + 1) % 4 == 0:
            sign = torch.lerp(sign, sign.mT, .5)
    part = torch.baddbmm(matrices, matrices, sign, beta=.5, alpha=.5 if positive else -.5)
    return torch.lerp(part, part.mT, .5)[:, :size, :size]


def _polynomial_psd_projection(matrices, steps, torch):
    """Approximate the positive part of Hermitian matrices without an eigensolve.

For |x| <= 1, x <- (3*x - x**3)/2 approaches sign(x). Applying this
polynomial to A/alpha gives (A + A*sign(A))/2, the positive part of A.
Real block matrices permit fast real GPU matrix products. Finite iteration
and floating-point errors are allowed here; the dual check accounts for them.
"""
    n = matrices.shape[-1]
    a = torch.cat((torch.cat((matrices.real, -matrices.imag), dim=-1),
                   torch.cat((matrices.imag, matrices.real), dim=-1)), dim=-2)
    positive = _symmetric_spectral_part(a, steps, torch, positive=True)
    return torch.complex((positive[:, :n, :n]+positive[:, n:, n:])*.5,
                         (positive[:, n:, :n]-positive[:, :n, n:])*.5)


def fourier_bound_gpu(c, labels, budget_s=60.0, max_iterations=10000, rho=.2,
                      workers=8, *, device="cuda", precision="float32",
                      projection="polynomial", polynomial_steps=24,
                      check_every=100, relative_gap_tolerance=0., initial_dual=None,
                      initial_probabilities=None, upper_target=None):
    """Optimize on the requested Torch device and independently check the dual.

    ``device='cpu'`` is useful for testing the same tensor code without CUDA.
    Single precision has a convergence floor; it can provide a valid useful
    bound without being accurate enough to close a 1e-6 certification gap.
    The time budget includes initialization and checks, but an individual GPU
    operation or final check can overrun it. This is an experimental bound, not
    a replacement for the default branch-and-bound solver.
    """
    start = time.perf_counter()
    if not math.isfinite(budget_s) or budget_s < 0 or max_iterations < 0:
        raise ValueError("budgets must be nonnegative and finite")
    if precision not in ("float32", "float64"):
        raise ValueError("precision must be float32 or float64")
    if projection not in ("polynomial", "eigh"):
        raise ValueError("projection must be polynomial or eigh")
    if not isinstance(polynomial_steps, int) or polynomial_steps < 1:
        raise ValueError("polynomial_steps must be a positive integer")
    if not isinstance(check_every, int) or check_every < 1:
        raise ValueError("check_every must be a positive integer")
    if not math.isfinite(relative_gap_tolerance) or not 0 <= relative_gap_tolerance < 1:
        raise ValueError("relative_gap_tolerance must be in [0, 1)")
    # Reuse the CPU input validation and initial independently checked bound.
    initial = fourier_bound(c, labels, budget_s=0, max_iterations=0,
                            rho=rho, workers=workers)
    if upper_target is not None and not math.isfinite(upper_target):
        raise ValueError("the requested upper bound must be finite")
    if initial_dual is not None:
        initial_dual = np.asarray(initial_dual, dtype=float)
        if initial_dual.shape != c.shape or not np.isfinite(initial_dual).all():
            raise ValueError("invalid initial Fourier multipliers")
        candidate = dual_upper_bound(c, initial_dual)
        if candidate < initial.upper_bound:
            initial.upper_bound, initial.dual = candidate, initial_dual.copy()
    if initial_probabilities is not None:
        initial_probabilities = np.asarray(initial_probabilities, dtype=float)
        if initial_probabilities.shape != c.shape or not np.isfinite(initial_probabilities).all():
            raise ValueError("invalid initial pair probabilities")
        initial.probabilities = initial_probabilities.copy()
    def sufficient(upper):
        if upper_target is not None:
            return upper <= upper_target
        return (upper-initial.primal <= 1e-6 or
                initial.primal >= (1-relative_gap_tolerance)*upper)

    if max_iterations == 0 or time.perf_counter()-start >= budget_s or sufficient(initial.upper_bound):
        initial.elapsed_s = time.perf_counter()-start
        return initial
    import torch

    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use the CPU Fourier backend")
    dtype = torch.float32 if precision == "float32" else torch.float64
    coefficient = torch.as_tensor(c, dtype=dtype, device=device)
    p = torch.as_tensor(initial.probabilities, dtype=dtype, device=device)
    cone = p.clone()
    u = (torch.zeros_like(cone) if initial_dual is None
         else torch.as_tensor(initial_dual/rho, device=device, dtype=dtype))
    n, _, k = c.shape
    diagonal = torch.arange(n, device=device)
    simplex_denominator = torch.arange(1, k+1, dtype=dtype, device=device)
    best = initial.upper_bound
    best_dual = initial.dual
    iteration = checked_iteration = 0
    old_precision = torch.get_float32_matmul_precision()
    try:
        # Restore this process-global setting even if a CUDA operation fails.
        # Reduced-mantissa tensor products leave a visible residual floor on
        # these small matrices. Full float32 products still avoid eigensolves.
        torch.set_float32_matmul_precision("highest")
        with (ThreadPoolExecutor(max_workers=workers) if workers > 1
              else nullcontext()) as pool:
            mapper = pool.map if pool is not None else map

            def check_dual():
                nonlocal best, best_dual, checked_iteration
                # Multiplication takes place in double precision too. No
                # rounded tensor objective or PSD residual is trusted here.
                candidate_dual = rho*u.detach().cpu().numpy().astype(np.float64)
                candidate = dual_upper_bound(c, candidate_dual, map_fn=mapper)
                if candidate < best:
                    best, best_dual = candidate, candidate_dual
                checked_iteration = iteration

            while iteration < max_iterations and time.perf_counter()-start < budget_s:
                values = cone-u+coefficient/rho
                ordered = values.sort(dim=-1, descending=True).values
                thresholds = (ordered.cumsum(-1)-1)/simplex_denominator
                count = (ordered > thresholds).sum(-1, keepdim=True).clamp_min(1)
                threshold = thresholds.gather(-1, count-1)
                p = (values-threshold).clamp_min(0)
                p[diagonal, diagonal] = 0
                p[diagonal, diagonal, 0] = 1
                relaxed = 1.6*p-.6*cone
                spectral = torch.fft.rfft(relaxed+u, dim=-1, norm="ortho").permute(2, 0, 1)
                spectral = (spectral+spectral.mH)*.5
                if projection == "polynomial":
                    projected = _polynomial_psd_projection(spectral, polynomial_steps, torch)
                else:
                    eigenvalues, eigenvectors = torch.linalg.eigh(spectral)
                    projected = (eigenvectors*eigenvalues.clamp_min(0)[:, None, :]) @ eigenvectors.mH
                updated = torch.fft.irfft(projected.permute(1, 2, 0), n=k,
                                          dim=-1, norm="ortho")
                u += relaxed-updated
                cone = updated
                iteration += 1
                if str(device).startswith("cuda"):
                    # Bound the amount of queued work when checking the clock.
                    torch.cuda.synchronize(device)
                if iteration % check_every == 0:
                    check_dual()
                    if sufficient(best):
                        break
            if checked_iteration != iteration:
                check_dual()
    finally:
        torch.set_float32_matmul_precision(old_precision)
    return FourierBound(best, initial.primal, best_dual, iteration,
                        time.perf_counter()-start,
                        p.detach().cpu().numpy().astype(np.float64))
